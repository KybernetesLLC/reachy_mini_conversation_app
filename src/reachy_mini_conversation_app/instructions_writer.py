"""The writer of his instructions: the one sender of a realtime session's instructions.

His instructions are composed from the companion's parts (`parts.py`) and the profile: the
session block, S (the talk's earlier part in short), the recent text messages he answered, "just
now", the profile, then the moment's line. `take` and `compose` are pure: `take` turns a changed
parts record into a new view and the reasons it must go at once, and `compose` turns a view into
text. `InstructionsWriter` holds one session's view and decides when to send it, and after a
write it deletes the items that the S or the session block it carries now covers.

See: docs/formal/conversation-d (the companion's repo), ConvoAll.
"""

from __future__ import annotations
import time
import asyncio
import logging
from typing import Any, Callable
from collections import deque
from dataclasses import replace, dataclass
from collections.abc import Mapping


logger = logging.getLogger(__name__)

BATCH_SECONDS = 1.0  # a batched change waits this long for others to join it
BATCHED_GAP_SECONDS = 5.0  # batched writes go at most this often; at-once writes are never held
DROP_WAIT_SECONDS = 30.0  # a reported drop or trim whose block has not come by then is let go
WRITES_WINDOW_SECONDS = 60.0  # the send log counts the writes in this window
CHARACTERS_PER_TOKEN = 3.5  # the send log's token estimate
S_HEADING = "### Earlier in this talk, in short"
MESSAGES_HEADING = "### Thoughts you answered in this conversation"
NOW_HEADING = "### Just now"
NOW_PART = "now"
LINE_PART = "line"
LINE_HEADING = "### This moment"
# The reasons a "just now" or line change goes at once. None of them starts the drop
# detector's measure again: only a change to the block or S does.
SPEAKER_CHANGED = "the speaker changed"
GUEST_ARRIVED = "a guest arrived"
AGENDA_GUARDED = "the agenda guarded"
NOW_DROPPED = "just now dropped"
LINE_CHANGED = "the moment's line"
J_REASONS = frozenset({SPEAKER_CHANGED, GUEST_ARRIVED, AGENDA_GUARDED, NOW_DROPPED, LINE_CHANGED})
_NO_VERSION = float("-inf")


@dataclass(frozen=True)
class Block:
    """The session block he is told.

    Attributes:
        text: The block as he reads it.
        top: The highest turn row it holds.
        through: The drop or trim item it was bounded for, or None.
        s: The S it is cut at, or None.
        version: The parts link's version; 0 is the file read at the session's open.
        at: When it was taken (monotonic seconds).
        catch_up: The bound the companion marked as a reconnect's catch-up, or None.

    """

    text: str
    top: int
    through: str | None
    s: dict[str, Any] | None
    version: int
    at: float
    catch_up: int | None = None


@dataclass(frozen=True)
class Now:
    """The companion's "now" part as taken: its value, version and expiry (monotonic seconds)."""

    value: dict[str, Any]
    version: int
    expires_at: float | None


@dataclass(frozen=True)
class Line:
    """The companion's "line" part as taken.

    Attributes:
        item: The person's item whose reply the line was thought for.
        call: The moment thinker's call number.
        text: The line he is shown.
        version: The part's version.
        expires_at: Its expiry (monotonic seconds), or None.
        at: When this version was taken (monotonic seconds).

    """

    item: str
    call: int
    text: str
    version: int
    expires_at: float | None
    at: float


@dataclass(frozen=True)
class View:
    """What one realtime session's instructions are composed from.

    Attributes:
        base: The profile's instructions.
        session: The session's memory_read_at (monotonic seconds), or None.
        block: The session block.
        s: S, or None.
        s_at: When S was taken (monotonic seconds).
        messages: The lines of the recent text messages he answered.
        now: The "just now" part, or None.
        line: The moment's line, or None.
        open_item: The person's item whose transcript has not ended, or None.
        heard: The heard item at that turn's speech_started: the item a line must be keyed by.

    """

    base: str
    session: float | None
    block: Block
    s: dict[str, Any] | None
    s_at: float
    messages: tuple[str, ...] = ()
    now: Now | None = None
    line: Line | None = None
    open_item: str | None = None
    heard: str | None = None


def take(view: View, held: Mapping[str, Any], now: float) -> tuple[View, list[str]]:
    """Return the view after the parts record changed, and the reasons it must go at once.

    The block part is taken only when it is this session's and newer than the block held. S is
    the newest, by its own version, of the S held, the block's and the parts link's, so an
    older S never replaces a newer one and a clear is never undone.

    Args:
        view: The view before the change.
        held: The parts record (`parts.Part` by name), as the console holds it now.
        now: The time of the take (monotonic seconds).

    Returns:
        The new view, and why it goes at once; no reasons means it is batched.

    """
    reasons: list[str] = []
    block, block_reason = _newer_block(view, held.get("block"), now)
    if block_reason:
        reasons.append(block_reason)
    s, s_at = view.s, view.s_at
    for candidate in (block.s, _s_record(getattr(held.get("summary"), "value", None))):
        if candidate is not None and s_version(candidate) > s_version(s):
            s, s_at = candidate, now
    if s is not view.s:
        reasons.append("S joined" if s is not None and s.get("text") else "S cleared")
    # An answered message goes at once from `parts_changed`, with no measure reset, so only a
    # clear of the messages is a reason here.
    messages = part_messages(held.get("messages"))
    if view.messages and not messages:
        reasons.append("messages cleared")
    line = part_line(held.get(LINE_PART), now)
    if line is not None and view.line is not None and line.version == view.line.version:
        line = view.line  # the same version keeps its arrival time
    taken = replace(
        view,
        block=block,
        s=s,
        s_at=s_at,
        messages=messages,
        now=part_now(held.get(NOW_PART), now),
        line=line,
    )
    reasons += _now_reasons(view, taken)
    if line_text(taken) != line_text(view):
        reasons.append(LINE_CHANGED)
    return taken, reasons


def _newer_block(view: View, part: Any, now: float) -> tuple[Block, str | None]:
    """Return the block to hold after a block part came, and why it goes at once, if it does."""
    if part is None or part.session is None or part.session != view.session:
        return view.block, None
    if part.version <= view.block.version:
        return view.block, None
    block = part_block(part, now)
    if block is None:
        return view.block, None
    if block.through is not None and block.through != view.block.through:
        return block, "a drop's block"
    if block.catch_up is not None and block.catch_up != view.block.catch_up:
        return block, "the catch-up"
    return block, None


def part_block(part: Any, at: float) -> Block | None:
    """Return the block from the companion's "block" part, or None for a value that is not one."""
    value = getattr(part, "value", None)
    if not isinstance(value, dict) or not isinstance(value.get("text"), str):
        return None
    through = value.get("through")
    return Block(
        value["text"],
        _row(value.get("top")),
        through if isinstance(through, str) and through else None,
        _s_record(value.get("s")),
        int(getattr(part, "version", 0)),
        at,
        value["catch_up"] if _row(value.get("catch_up")) else None,
    )


def _row(raw: object) -> int:
    """Return a turn row number, or 0 for a value that is not one."""
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else 0


def _s_record(raw: object) -> dict[str, Any] | None:
    """Return an S record (its text, version and cut), or None for a value that is not one."""
    if not isinstance(raw, dict):
        return None
    version = raw.get("version")
    if isinstance(version, bool) or not isinstance(version, (int, float)):
        return None
    return raw


def s_version(s: Mapping[str, Any] | None) -> float:
    """Return S's own version; no S is older than any."""
    return float(s["version"]) if s is not None else _NO_VERSION


def part_messages(part: Any) -> tuple[str, ...]:
    """Return the lines of the companion's "messages" part; none for a clear or no part."""
    value = getattr(part, "value", None)
    if not isinstance(value, list):
        return ()
    return tuple(line for line in value if isinstance(line, str) and line.strip())


def part_line(part: Any, at: float) -> Line | None:
    """Return the companion's "line" part, or None.

    None is no part, a clear, a value that is not one, or a part past its expiry at `at`.
    """
    value = getattr(part, "value", None)
    if not isinstance(value, dict):
        return None
    expires_at = getattr(part, "expires_at", None)
    if expires_at is not None and expires_at <= at:
        return None
    item, text, call = value.get("item"), value.get("text"), value.get("call")
    if not isinstance(item, str) or not item or not isinstance(text, str) or not text.strip():
        return None
    return Line(
        item,
        call if isinstance(call, int) and not isinstance(call, bool) else 0,
        text.strip(),
        int(getattr(part, "version", 0)),
        expires_at,
        at,
    )


def part_now(part: Any, at: float) -> Now | None:
    """Return the companion's "now" part, or None.

    None is no part, a clear, a value that is not one, or a part past its expiry at `at`.
    """
    value = getattr(part, "value", None)
    if not isinstance(value, dict):
        return None
    expires_at = getattr(part, "expires_at", None)
    if expires_at is not None and expires_at <= at:
        return None
    return Now(value, int(getattr(part, "version", 0)), expires_at)


def _now_reasons(before: View, after: View) -> list[str]:
    """Return why a change to "just now" goes at once: a drop, the speaker, a guest, the agenda."""
    reasons = []
    if before.now is not None and after.now is None:
        reasons.append(NOW_DROPPED)
    elif now_speaker(after) != now_speaker(before):
        reasons.append(SPEAKER_CHANGED)
    if _has_guest(after.now) and not _has_guest(before.now):
        reasons.append(GUEST_ARRIVED)
    if _is_agenda_guarded(after.now) and not _is_agenda_guarded(before.now):
        reasons.append(AGENDA_GUARDED)
    return reasons


def now_speaker(view: View) -> str | None:
    """Return the speaker line shown in this view, or None.

    The speaker's decision must not be stamped before the view's session (its memory_read_at,
    on the same monotonic clock), so a speaker decided for an earlier session is never shown.
    """
    now = view.now
    speaker = now.value.get("speaker") if now is not None else None
    if not isinstance(speaker, dict) or view.session is None:
        return None
    text, at = speaker.get("text"), speaker.get("at")
    if not isinstance(text, str) or not text.strip():
        return None
    if isinstance(at, bool) or not isinstance(at, (int, float)) or at < view.session:
        return None
    return text.strip()


def _has_guest(now: Now | None) -> bool:
    return now is not None and now.value.get("guest") is True


def _is_agenda_guarded(now: Now | None) -> bool:
    """Return whether a guest's presence changed a line of his agenda."""
    return now is not None and now.value.get("guarded") is True


def line_text(view: View) -> str:
    """Return the "### This moment" section, or "" when no line is shown."""
    line = shown_line(view)
    return "" if line is None else f"{LINE_HEADING}\n{line.text}"


def shown_line(view: View) -> Line | None:
    """Return the line shown in this view, or None.

    A line is shown only while a person's turn is open and the line is keyed by the heard item,
    so a line for an older exchange, or one that comes after its turn ended, is never shown.
    """
    line = view.line
    if line is None or view.open_item is None or line.item != view.heard:
        return None
    return line


def compose(view: View) -> str:
    """Return his instructions: the block, S, the messages, "just now", the profile, the line."""
    sections = [view.block.text.strip()]
    if view.s is not None and str(view.s.get("text") or "").strip():
        sections.append(f"{S_HEADING}\n{' '.join(str(view.s['text']).split())}")
    if view.messages:
        sections.append(f"{MESSAGES_HEADING}\n" + "\n".join(view.messages))
    sections.append(now_text(view))
    sections.append(view.base.strip())
    sections.append(line_text(view))
    return "\n\n".join(section for section in sections if section)


def now_text(view: View) -> str:
    """Return the "### Just now" section, or "" when it has nothing to say.

    The time, who is here, the speaker shown, his agenda, then the lines, in the companion's
    order and words.
    """
    now = view.now
    if now is None:
        return ""
    time_line = now.value.get("time")
    lines = [time_line.strip()] if isinstance(time_line, str) and time_line.strip() else []
    lines += _text_lines(now.value.get("here"))
    speaker = now_speaker(view)
    if speaker:
        lines.append(speaker)
    lines += _text_lines(now.value.get("agenda"))
    lines += _text_lines(now.value.get("lines"))
    return f"{NOW_HEADING}\n" + "\n".join(lines) if lines else ""


def _text_lines(raw: object) -> list[str]:
    """Return the non-blank strings of a list, stripped; none for a value that is not a list."""
    if not isinstance(raw, list):
        return []
    return [line.strip() for line in raw if isinstance(line, str) and line.strip()]


def file_block(text: str, header: Mapping[str, Any], at: float) -> Block:
    """Return the block as read from the companion's file at a session's open."""
    return Block(text, _row(header.get("top")), None, _s_record(header.get("s")), 0, at)


class InstructionsWriter:
    """The one sender of his session instructions, on the handler's loop.

    When each change goes:
    - a join or clear of S, a clear of the messages, the reconnect's catch-up and a drop's block
      go at once, and start the drop detector's measure again;
    - an answered message and the "just now" reasons (J_REASONS) go at once, and do not;
    - any other change is batched: BATCH_SECONDS after it, and never sooner than
      BATCHED_GAP_SECONDS after the last write of any kind;
    - at a reply's done, at speech_started, and at an empty or failed end of the open item, any
      pending change goes;
    - after the write that carries a newly joined S, the items S covers are deleted; after a
      drop's block, the items through the reported item.

    Attributes:
        view: The session's view, or None before a session's open.
        sent: The instructions the session holds, as last written.
        on_sent: Called when the drop detector's measure must start again.
        clock: The monotonic clock.

    """

    def __init__(
        self,
        prune: Any,
        *,
        connection: Callable[[], Any],
        clock: Callable[[], float] = time.monotonic,
        batch_s: float = BATCH_SECONDS,
        gap_s: float = BATCHED_GAP_SECONDS,
        on_sent: Callable[[], None] | None = None,
    ) -> None:
        """Hold no view until a session's open.

        Args:
            prune: The session's TalkPrune, which deletes the items S or a drop covers.
            connection: Returns the realtime connection, or None while there is none.
            clock: The monotonic clock.
            batch_s: Seconds a batched change waits.
            gap_s: The least seconds between a write and a batched write.
            on_sent: Called when the drop detector's measure must start again.

        """
        self.prune = prune
        self._connection = connection
        self.clock = clock
        self.batch_s = batch_s
        self.gap_s = gap_s
        self.on_sent = on_sent
        self.view: View | None = None
        self.sent: str | None = None
        self._deleted_s_version = _NO_VERSION
        self._drop: str | None = None  # the drop or trim item reported, until its block goes
        self._drop_at = 0.0
        self._write_times: deque[float] = deque()
        self._lock: asyncio.Lock | None = None
        self._batch: asyncio.Task[None] | None = None
        self._send_tasks: set[asyncio.Task[None]] = set()
        self._held: Mapping[str, Any] = {}  # the parts record last taken; the expiry takes it again
        self._expiry: asyncio.TimerHandle | None = None
        self._line_sent: Line | None = None  # the line the last write showed
        self._line_sent_at = 0.0

    # --- a session's open ---------------------------------------------------------------------

    def connect(
        self,
        session: float | None,
        base: str,
        text: str,
        header: Mapping[str, Any],
        held: Mapping[str, Any],
    ) -> str:
        """Start a new session's view and return the instructions its config carries.

        A new session has no items, so S's deletes are spent and no drop is pending.

        Args:
            session: The session's memory_read_at (monotonic seconds).
            base: The profile's instructions.
            text: The session block as read from the companion's file.
            header: That file's header: its top row and the S it is cut at.
            held: The parts record as the console holds it.

        """
        now = self.clock()
        block = file_block(text, header, now)
        view, _ = take(View(base, session, block, block.s, now), held, now)
        self.view, self.sent, self._drop = view, None, None
        self._line_sent = None
        self._log_line_taken(None)
        self._deleted_s_version = s_version(view.s)
        if self._batch is not None:
            self._batch.cancel()
            self._batch = None
        self._held = held
        self._arm_expiry()
        return compose(view)

    async def open(self, conn: Any, session_config: Mapping[str, Any]) -> None:
        """Send the session's first write: its config whole, with the instructions composed.

        Raises:
            Exception: As `session.update` raises.

        """
        await conn.session.update(session=session_config)
        self.sent = session_config.get("instructions")
        self._log("the session's open", self.sent or "")
        if self.view is not None and compose(self.view) != self.sent:
            self._schedule()  # a part came between the read and the write

    # --- what changes the view ------------------------------------------------------------------

    def current(self, *, line: bool = True) -> str | None:
        """Return the instructions as composed now, or None before a session's open.

        Args:
            line: False leaves the moment's line out, for a create other than his reply.

        """
        if self.view is None:
            return None
        return compose(self.view if line else replace(self.view, line=None))

    def line_held(self) -> bool:
        """Return whether a line is shown in the view or is in what the session last got."""
        return self.view is not None and (shown_line(self.view) is not None or self._line_sent is not None)

    def parts_changed(self, held: Mapping[str, Any]) -> None:
        """Take the companion's changed parts record, and send or batch what it changes."""
        if self.view is None:
            return
        self._held = held
        messages_before, line_before = self.view.messages, self.view.line
        view, reasons = take(self.view, held, self.clock())
        self.view = view
        self._log_line_taken(line_before)
        self._arm_expiry()
        if reasons:
            self._send_now(", ".join(reasons), measure=any(r not in J_REASONS for r in reasons))
        elif view.messages and view.messages != messages_before:
            self._send_now("a message answered", measure=False)
        elif compose(view) != self.sent:
            self._schedule()

    def report_drop(self, item: str | None) -> None:
        """Note a reported drop's or trim's item: its items go after the block naming it."""
        self._drop, self._drop_at = item, self.clock()

    def drop_pending(self) -> bool:
        """Return whether a reported drop or trim waits for its block.

        A block not come in DROP_WAIT_SECONDS is let go and logged; its items stay in the chat
        until the next trim or S.
        """
        if self._drop is not None and self.clock() - self._drop_at > DROP_WAIT_SECONDS:
            logger.info("Talk prune: no block for the reported item in %.0f s; let go", DROP_WAIT_SECONDS)
            self._drop = None
        return self._drop is not None

    def want(self, why: str) -> None:
        """Batch a send asked for from outside (a session opened on a live connection)."""
        if self.view is not None:
            logger.debug("Instructions wanted (%s)", why)
            self._schedule()

    def pending(self) -> bool:
        """Return whether the composition differs from what the session holds."""
        return self.view is not None and compose(self.view) != self.sent

    async def at_done(self) -> None:
        """Send any pending change at a reply's done; the caller awaits it before the done event."""
        if self.pending():
            await self.send("a reply's done")

    # --- the person's turn ----------------------------------------------------------------------

    async def turn_started(self, item: str | None, heard: str | None) -> None:
        """Open the person's turn at speech_started and send any pending change in one write.

        The line is taken again from the record, so one past its expiry is dropped here. The
        write does not start the drop detector's measure again.

        Args:
            item: speech_started's item: the open item.
            heard: The heard item: the key a line must carry to be shown.

        """
        if self.view is None:
            return
        line = part_line(self._held.get(LINE_PART), self.clock())
        if line is not None and self.view.line is not None and line.version == self.view.line.version:
            line = self.view.line  # the same version keeps its arrival time
        self.view = replace(self.view, open_item=item or None, heard=heard or None, line=line)
        if self.pending():
            await self.send("speech started")

    def turn_ended(self, item: str | None, text: bool = False) -> bool:
        """End the open item at its transcript's end (completed, empty, or failed).

        Nothing is sent: after a transcript with text the line stays on the server for his
        reply, and the reply's done withdraws it.

        Args:
            item: The item whose transcript ended.
            text: Whether the transcript had text; only then is the line's timing logged.

        Returns:
            Whether it was the open item.

        """
        if self.view is None or not item or self.view.open_item != item:
            return False
        if text:
            self._log_line_in_time()
        self.view = replace(self.view, open_item=None)
        return True

    async def at_empty_end(self, item: str | None, why: str) -> bool:
        """End the open item at an empty or failed transcript, and send any pending change.

        The caller awaits it before the empty turn's re-create, so the re-create never reads
        the line. The write does not start the drop detector's measure again.

        Returns:
            Whether it was the open item.

        """
        if not self.turn_ended(item):
            return False
        if self.pending():
            await self.send(why)
        return True

    def _arm_expiry(self) -> None:
        """Set the one timer at the held "now" part's expiry.

        A silent companion or a dead link leaves him no "just now" rather than a stale one.
        """
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None
        now = self.view.now if self.view is not None else None
        if now is None or now.expires_at is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # no loop: the next take drops it
            return
        self._expiry = loop.call_later(max(0.0, now.expires_at - self.clock()), self._expired)

    def _expired(self) -> None:
        """Take the parts again at "now"'s expiry, and send the drop at once."""
        self._expiry = None
        if self.view is None:
            return
        view, reasons = take(self.view, self._held, self.clock())
        self.view = view
        if reasons:
            self._send_now(", ".join(reasons), measure=any(r not in J_REASONS for r in reasons))
        else:
            self._arm_expiry()  # the clock read early: wait again

    # --- sending --------------------------------------------------------------------------------

    def _schedule(self) -> None:
        """Start the batch's send, unless one is already waiting."""
        if self._batch is not None and not self._batch.done():
            return
        try:
            self._batch = asyncio.get_running_loop().create_task(self._send_after_batch())
        except RuntimeError:  # no loop: the next done or join sends it
            self._batch = None

    async def _send_after_batch(self) -> None:
        await asyncio.sleep(self.batch_s)
        last = self._write_times[-1] if self._write_times else None
        if last is not None:
            wait_seconds = last + self.gap_s - self.clock()
            if wait_seconds > 0:
                await asyncio.sleep(wait_seconds)
        await self.send("a part changed")

    def _send_now(self, why: str, *, measure: bool = True) -> None:
        try:
            task = asyncio.get_running_loop().create_task(self.send(why, measure=measure))
        except RuntimeError:
            return
        self._send_tasks.add(task)
        task.add_done_callback(self._send_tasks.discard)

    async def send(self, why: str, *, measure: bool = False) -> None:
        """Write the composition when it changed, then the deletes it makes due.

        One send runs at a time, and a send never raises: a failure is logged. Deletes shrink the
        chat on purpose, so once they are done the drop detector's measure starts again.

        Args:
            why: The reason, for the log.
            measure: Whether a write starts the drop detector's measure again: true for a write
                that changes the block or S at once, false for a done or batched write, or a
                drop would never show.

        """
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            conn, view = self._connection(), self.view
            if conn is None or view is None:
                return
            target = compose(view)
            if target != self.sent:
                try:
                    await conn.session.update(session={"type": "realtime", "instructions": target})
                except Exception as exc:  # the boundary: a failed write leaves the session as it was
                    logger.warning("Instructions not sent (%s): %s", why, exc)
                    return
                self.sent = target
                self._note_write(why, view, target)
                if measure and self.on_sent is not None:
                    self.on_sent()
            try:
                deleted = await self._delete_covered(conn, view)
            except Exception as exc:  # the boundary: some deletes may have gone
                logger.warning("Talk prune: not applied (%s): %s", why, exc)
                deleted = 1
            if deleted and self.on_sent is not None:
                self.on_sent()

    def _note_write(self, why: str, view: View, target: str) -> None:
        """Record a write's time and log it, with the line it shows."""
        now = self.clock()
        self._write_times.append(now)
        while self._write_times and self._write_times[0] < now - WRITES_WINDOW_SECONDS:
            self._write_times.popleft()
        self._log(why, target)
        self._log_line_written(why, shown_line(view), now)

    async def _delete_covered(self, conn: Any, view: View) -> int:
        """Delete the items a newly joined S or a drop's block now covers; return the count."""
        deleted = 0
        s = view.s
        if s is not None and s_version(s) > self._deleted_s_version:
            self._deleted_s_version = s_version(s)
            if s.get("text"):
                up_to = s.get("up_to")
                up_to = float(up_to) if isinstance(up_to, (int, float)) else None
                # by its cut item, or by its time when the item is not in this session's ledger
                deleted += await self.prune.delete_before(conn, s.get("cut") or None, up_to=up_to)
        if self._drop is not None and view.block.through == self._drop:
            item, self._drop = self._drop, None
            deleted += await self.prune.delete_before(conn, item, through=True)
        return deleted

    # --- logs: counts, versions and timings, never the text -------------------------------------

    def _log_line_taken(self, before: Line | None) -> None:
        """Log a newly taken line version, and whether its turn is open."""
        view = self.view
        line = view.line if view is not None else None
        if view is None or line is None or (before is not None and before.version == line.version):
            return
        if line.item != view.heard:
            where = "before its turn"  # shown at the next speech_started
        elif view.open_item is not None:
            where = "its turn open"  # shown at once
        else:
            where = "late, its turn ended"  # never shown
        logger.info(
            "Moment line taken: call %d, v%d, %s; %s",
            line.call,
            line.version,
            where,
            _expiry_left(line, line.at),
        )

    def _log_line_in_time(self) -> None:
        """Log, at the transcript's end, whether the line keyed by the heard item was written."""
        view, now = self.view, self.clock()
        shown = shown_line(view) if view is not None else None
        sent = self._line_sent
        if shown is not None and sent is not None and sent.version == shown.version:
            logger.info(
                "Moment line in time: v%d, written %.2f s before the turn's end",
                shown.version,
                now - self._line_sent_at,
            )
        elif shown is not None:
            logger.info("Moment line not in time: v%d taken, not yet written", shown.version)
        else:
            logger.info("Moment line not in time: none for the heard item")

    def _log_line_written(self, why: str, shown: Line | None, now: float) -> None:
        """Log a write that showed a new line or withdrew one."""
        sent, self._line_sent = self._line_sent, shown
        if shown is not None and (sent is None or sent.version != shown.version):
            self._line_sent_at = now
            logger.info(
                "Moment line written (%s): call %d, v%d, %.2f s after it was taken; %s",
                why,
                shown.call,
                shown.version,
                now - shown.at,
                _expiry_left(shown, now),
            )
        elif shown is None and sent is not None:
            logger.info(
                "Moment line withdrawn (%s): call %d, v%d, shown %.1f s",
                why,
                sent.call,
                sent.version,
                now - self._line_sent_at,
            )

    def _log(self, why: str, text: str) -> None:
        """Log a write: its size, and each part's version and age."""
        view, now = self.view, self.clock()
        if view is None:
            return
        block = view.block
        logger.info(
            "Instructions sent (%s): %d chars, about %d tokens; block v%d to row %d, %.1f s old; "
            "%s; %d message(s); %s; %s; %d write(s) in the last minute",
            why,
            len(text),
            round(len(text) / CHARACTERS_PER_TOKEN),
            block.version,
            block.top,
            now - block.at,
            _s_summary(view, now),
            len(view.messages),
            _now_summary(view, now),
            "a line shown" if shown_line(view) is not None else "no line",
            len(self._write_times),
        )


def _expiry_left(line: Line, now: float) -> str:
    """Return how long a line has to its expiry, for the log."""
    expires_at = line.expires_at
    return "no expiry" if expires_at is None else f"{expires_at - now:.1f} s to its expiry"


def _s_summary(view: View, now: float) -> str:
    """Return S's version, state and age, for the send log."""
    s = view.s
    if s is None:
        return "no S"
    state = "cleared" if not s.get("text") else "held"
    return f"S v{s_version(s):.3f} {state}, {now - view.s_at:.1f} s old"


def _now_summary(view: View, now: float) -> str:
    """Return "just now"'s version and age, and whether its speaker is shown, for the send log."""
    part = view.now
    if part is None:
        return "no just now"
    at = part.value.get("at_mono")
    age = f", {now - at:.1f} s old" if isinstance(at, (int, float)) and not isinstance(at, bool) else ""
    speaker = ", its speaker shown" if now_speaker(view) else ""
    return f"just now v{part.version}{age}{speaker}"
