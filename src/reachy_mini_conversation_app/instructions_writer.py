"""Speech capability: the one sender of his session instructions and of the tail.

The writer takes a session's view from the parts held, decides when the front is written and when
the tail is replaced, and deletes what each write makes due. The front goes at a session's open,
with S's join or clear, and with a drop's or a trim's block. A tail is replaced by deleting it
and creating it again. The backend defers an item sent while a response runs, so the writer keeps
every tail id until the backend answers its delete.

What the parts hold is read in `told_parts`, and put into words in `told_text`. The logs give
counts, versions and timings, never the text.

See: docs/formal/conversation-d
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from reachy_companion.base.numeric import is_number

from reachy_mini_conversation_app.told_parts import (
    NO_VERSION,
    JsonFields,
    Line,
    Part,
    View,
    new_view,
    newest_line,
    s_version,
    take,
)
from reachy_mini_conversation_app.told_text import (
    LINE_HEADING,
    compose_front,
    compose_tail,
    now_speaker,
    shown_line,
    tail_tokens,
)

logger = logging.getLogger(__name__)

DROP_WAIT_SECONDS = 30.0  # a reported drop or trim whose block has not come by then is let go
# A tail delete answered "not found" may have overtaken its own create, which the backend
# defers while a response runs; a deferral lasts at most one reply. Past this, the item was
# folded by the backend's compaction or never made, and its id is let go.
NOT_FOUND_DEADLINE_SECONDS = 60.0
TAIL_ID_PREFIX = "tail_"


class SessionUpdates(Protocol):
    """The part of a realtime connection that changes the session."""

    async def update(self, *, session: Any) -> None:  # Any: the service client's own dict type
        """Send the session's new settings."""


class ItemUpdates(Protocol):
    """The part of a realtime connection that adds and deletes the talk's items."""

    async def create(self, *, item: Any) -> None:  # Any: the service client's own dict type
        """Add an item to the talk."""

    async def delete(self, *, item_id: str, event_id: str) -> None:
        """Delete an item; an error the service answers names `event_id`."""


class Conversation(Protocol):
    """The part of a realtime connection that holds the talk."""

    @property
    def item(self) -> ItemUpdates:
        """What adds and deletes its items."""


class Connection(Protocol):
    """A realtime connection, as far as the writer uses it."""

    @property
    def session(self) -> SessionUpdates:
        """What changes the session."""

    @property
    def conversation(self) -> Conversation:
        """The talk."""


class CoveredItems(Protocol):
    """What deletes the talk's items that S or a drop's block covers (the talk prune)."""

    async def delete_before(
        self,
        conn: Connection,
        item_id: str | None,
        *,
        through: bool = False,
        up_to: float | None = None,
    ) -> int:
        """Delete what arrived before an item, or before a wall-clock time; return the count."""


def is_tail_item(item_id: object) -> bool:
    """Return whether a conversation item is a tail: the writer names every tail it creates."""
    return isinstance(item_id, str) and item_id.startswith(TAIL_ID_PREFIX)


@dataclass
class TailIds:
    """The tail ids the writer has issued in one session and not yet seen deleted.

    Attributes:
        current: The id of the tail created last, or None before the first.
        echoed: Whether the backend has echoed the current tail's create.
        held: Every id not yet answered "deleted", with when a delete of it was first answered
            "not found" (monotonic seconds), or None.
        deletes: Each delete sent and not yet answered "not found", by its client event id.
        strays: Ids other than the current one that the backend echoed with no delete of them
            pending: a create that landed after its delete, so a second tail in the chat.
    """

    current: str | None = None
    echoed: bool = False
    held: dict[str, float | None] = field(default_factory=dict)
    deletes: dict[str, str] = field(default_factory=dict)
    strays: set[str] = field(default_factory=set)


class InstructionsWriter:
    """The one sender of his session instructions and of the tail, on the handler's loop.

    The front is written at a session's open, at once with S's join or clear, the catch-up or a
    drop's block, then the deletes that block or S makes due; and at the next done after `want`.
    The tail is replaced at every speech_started, a resumed turn's included, so each turn's
    reply reads a tail written for it; and when its text changed: while a turn is open, at a
    reply's done, at an empty or failed end, and before each response the handler starts itself,
    which never reads the moment's line. Each replacement deletes every id not yet answered
    "deleted", so a tail whose create the backend deferred is deleted again once it lands.

    Attributes:
        view: The session's view, or None before a session's open.
        front_sent: The instructions the session holds, as last written.
        tail_sent: The current tail's text, or None before the first.
        on_sent: Called when the drop detector's measure must start again.
        clock: The monotonic clock.
    """

    def __init__(
        self,
        prune: CoveredItems,
        *,
        connection: Callable[[], Connection | None],
        clock: Callable[[], float] = time.monotonic,
        on_sent: Callable[[], None] | None = None,
    ) -> None:
        """Hold no view until a session's open.

        Args:
            prune: The talk prune, which deletes the items S or a drop's block covers.
            connection: Returns the realtime connection, or None while there is none.
            clock: The monotonic clock.
            on_sent: Called when the drop detector's measure must start again.
        """
        self.prune = prune
        self._connection = connection
        self.clock = clock
        self.on_sent = on_sent
        self.view: View | None = None
        self.front_sent: str | None = None
        self.tail_sent: str | None = None
        self.tail = TailIds()
        self._note: str | None = None  # the note the current tail carries for one response
        self._front_wanted = False
        self._deleted_s_version = NO_VERSION
        self._drop: str | None = None  # the drop or trim item reported, until its block goes
        self._drop_at = 0.0
        self._lock: asyncio.Lock | None = None
        self._send_tasks: set[asyncio.Task[None]] = set()
        self._held: Mapping[str, Part] = {}  # the parts last taken; the expiry takes them again
        self._expiry: asyncio.TimerHandle | None = None
        self._line_sent: Line | None = None  # the line the current tail shows
        self._line_sent_at = 0.0

    # --- a session's open ---------------------------------------------------------------------

    def connect(
        self,
        session: float | None,
        base: str,
        text: str,
        header: JsonFields,
        held: Mapping[str, Part],
    ) -> str:
        """Start a new session's view and return the front its config carries.

        A new session's chat is empty: S's deletes are spent, no drop is pending and no tail
        exists.

        Args:
            session: The session's memory_read_at (monotonic seconds).
            base: The profile's instructions.
            text: The session block as read from its file.
            header: That file's header: the block's top row and the S it is cut at.
            held: The parts held, by name.
        """
        view = new_view(session, base, held, text=text, header=header, now=self.clock())
        self.view, self.front_sent, self._drop = view, None, None
        self.tail, self.tail_sent, self._note, self._front_wanted = TailIds(), None, None, False
        self._line_sent = None
        self._log_line_taken(None)
        self._deleted_s_version = s_version(view.s)
        self._held = held
        self._arm_expiry()
        return compose_front(view)

    async def open(self, conn: Connection, session_config: JsonFields) -> None:
        """Send the session's first write: its config whole, with the front composed.

        A part that came between the read and the write goes in a second front write at once.

        Raises:
            Exception: As `session.update` raises.
        """
        await conn.session.update(session=session_config)
        self.front_sent = session_config.get("instructions")
        self._log_front_sent("the session's open", self.front_sent or "")
        async with self._writer_lock():
            await self._write_front(conn, "the session's open", measure=False)

    # --- what changes the view ------------------------------------------------------------------

    def parts_changed(self, held: Mapping[str, Part]) -> None:
        """Take the parts held after a change, and send what must go now."""
        if self.view is None:
            return
        self._held = held
        self._take_held("a part changed")

    def _take_held(self, why: str) -> None:
        """Take the parts held: write the front if a reason says so, and an open turn's tail."""
        if self.view is None:
            return
        line_before = self.view.line
        view, reasons = take(self.view, self._held, self.clock())
        self.view = view
        self._log_line_taken(line_before)
        self._arm_expiry()
        if reasons:
            self._start(self.send(", ".join(reasons), measure=True))
        if view.open_item is not None and compose_tail(view, note=self._note) != self.tail_sent:
            self._start(self.replace_tail(f"{why} in an open turn"))

    def _arm_expiry(self) -> None:
        """Set the one timer at the expiry of the "now" part held.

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
        """Take the parts again at the "now" part's expiry, which drops it."""
        self._expiry = None
        self._take_held("just now expired")

    def _start(self, send: Coroutine[Any, Any, None]) -> None:
        """Run a send as its own task on the running loop; with no loop, it does not run."""
        try:
            task = asyncio.get_running_loop().create_task(send)
        except RuntimeError:
            send.close()
            return
        self._send_tasks.add(task)
        task.add_done_callback(self._send_tasks.discard)

    def report_drop(self, item: str | None) -> None:
        """Note a reported drop's or trim's item: its items go after the block naming it."""
        self._drop, self._drop_at = item, self.clock()

    def drop_pending(self) -> bool:
        """Return whether a reported drop or trim waits for its block.

        A block not come in DROP_WAIT_SECONDS is let go and logged; its items stay in the chat
        until the next trim or S.
        """
        if self._drop is not None and self.clock() - self._drop_at > DROP_WAIT_SECONDS:
            logger.info(
                "Talk prune: no block for the reported item in %.0f s; let go", DROP_WAIT_SECONDS
            )
            self._drop = None
        return self._drop is not None

    def want(self, why: str) -> None:
        """Ask for the front to be written at the next reply's done, if it changed."""
        if self.view is not None:
            logger.debug("Instructions wanted (%s)", why)
            self._front_wanted = True

    # --- the person's turn and the responses ----------------------------------------------------

    async def turn_started(self, item: str | None, heard: str | None) -> None:
        """Open the person's turn at speech_started and replace the tail for his reply.

        The line is taken again from the parts held, so one past its expiry is dropped here. The
        tail is replaced even when its text is unchanged: the backend's compaction may have
        folded the last one, and a create it deferred may still land.

        Args:
            item: speech_started's item: the open item.
            heard: The heard item: the key a line must carry to be shown.
        """
        if self.view is None:
            return
        line = newest_line(self.view.line, self._held, self.clock())
        self.view = replace(self.view, open_item=item or None, heard=heard or None, line=line)
        self._note = None
        await self.replace_tail("speech started", always=True)

    def turn_ended(self, item: str | None, *, text: bool = False) -> bool:
        """End the open item at its transcript's end (completed, empty, or failed).

        Nothing is sent: after a transcript with text the line stays in the tail for his reply,
        and the reply's done withdraws it.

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
        """End the open item at an empty or failed transcript, and withdraw its line.

        Returns:
            Whether it was the open item.
        """
        if not self.turn_ended(item):
            return False
        await self.replace_tail(why)
        return True

    async def at_done(self) -> None:
        """Bring the tail up to date at a reply's done, and the front if it was wanted.

        The caller awaits it before the done event is set, so no create goes ahead of it. A
        note for the response that ended is withdrawn.
        """
        self._note = None
        if self._front_wanted:
            self._front_wanted = False
            await self.send("a session opened on a live connection")
        await self.replace_tail("a reply's done")

    async def before_own_create(self, *, note: str | None = None) -> bool:
        """Replace the tail for a response the handler starts itself: no line, and `note` if given.

        Returns:
            False before a session's open, when no tail can be written; True otherwise.
        """
        if self.view is None:
            return False
        self._note = note
        await self.replace_tail("before a create of the fork's own", own_create=True)
        return True

    # --- the backend's answers about the tail ---------------------------------------------------

    def tail_created(self, item_id: str) -> None:
        """Note the backend's echo of a tail's create: the current one, or a stray.

        A stray is an older tail id echoed with no delete of it pending: its delete was answered,
        or its id let go at the deadline, before its create landed. It is held again, so the next
        replacement deletes it.
        """
        if item_id == self.tail.current:
            self.tail.echoed = True
        elif is_tail_item(item_id) and item_id not in self.tail.deletes.values():
            self.tail.held.setdefault(item_id, None)
            self.tail.strays.add(item_id)

    def tail_deleted(self, item_id: str | None) -> None:
        """Let go of a tail id the backend answered "deleted"."""
        if item_id is None or self.tail.held.pop(item_id, False) is False:
            return
        self.tail.strays.discard(item_id)
        self.tail.deletes = {
            event: held for event, held in self.tail.deletes.items() if held != item_id
        }

    def tail_not_found(self, event_id: str | None) -> None:
        """Note a tail delete answered "not found"; the id's deadline starts at the first."""
        item_id = self.tail.deletes.pop(event_id or "", None)
        if item_id is None or item_id not in self.tail.held:
            return
        self.tail.strays.discard(item_id)
        if self.tail.held[item_id] is None:
            self.tail.held[item_id] = self.clock()
            logger.info("Tail delete answered not found: %d id(s) held", len(self.tail.held))

    # --- sending --------------------------------------------------------------------------------

    async def send(self, why: str, *, measure: bool = False) -> None:
        """Write the front when it changed, then the deletes it makes due.

        One write runs at a time, and a write never raises: a failure is logged. Deletes shrink
        the chat on purpose, so once they are done the drop detector's measure starts again.

        Args:
            why: The reason, for the log.
            measure: Whether a front write starts the drop detector's measure again: true for a
                write that changes the block or S at once.
        """
        async with self._writer_lock():
            conn = self._connection()
            if conn is not None:
                await self._write_front(conn, why, measure=measure)

    async def _write_front(self, conn: Connection, why: str, *, measure: bool) -> None:
        """Write the front when it changed, then its deletes; the caller holds the lock."""
        view = self.view
        if view is None:
            return
        front = compose_front(view)
        if front != self.front_sent:
            try:
                await conn.session.update(session={"type": "realtime", "instructions": front})
            except Exception as exc:  # boundary: a failed write leaves the session as it was
                logger.warning("Instructions not sent (%s): %s", why, exc)
                logger.debug("Where the instructions' write failed", exc_info=True)
                return
            self.front_sent = front
            self._log_front_sent(why, front)
            if measure and self.on_sent is not None:
                self.on_sent()
        try:
            deleted = await self._delete_covered(conn, view)
        except Exception as exc:  # boundary: some deletes may have gone
            logger.warning("Talk prune: not applied (%s): %s", why, exc)
            logger.debug("Where the talk prune's deletes failed", exc_info=True)
            deleted = 1
        if deleted and self.on_sent is not None:
            self.on_sent()

    def _writer_lock(self) -> asyncio.Lock:
        """Return the lock that keeps the writer's sends in order: made on the first send."""
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def _delete_covered(self, conn: Connection, view: View) -> int:
        """Delete the items a newly joined S or a drop's block now covers; return the count.

        S's cut is by its cut item, or by its time when that item is not one of this session's.
        """
        deleted = 0
        s = view.s
        if s is not None and s_version(s) > self._deleted_s_version:
            self._deleted_s_version = s_version(s)
            if s.get("text"):
                up_to = s.get("up_to")
                up_to = float(up_to) if isinstance(up_to, (int, float)) else None
                deleted += await self.prune.delete_before(conn, s.get("cut") or None, up_to=up_to)
        if self._drop is not None and view.block.through == self._drop:
            item, self._drop = self._drop, None
            deleted += await self.prune.delete_before(conn, item, through=True)
        return deleted

    async def replace_tail(
        self, why: str, *, always: bool = False, own_create: bool = False
    ) -> None:
        """Replace the tail when its text changed: delete every held id, then create it anew.

        An unchanged tail is replaced too while a stray is in the chat, so a tail whose create
        landed after its delete never stays beside the current one. A replacement never raises: a
        failure is logged.

        Args:
            why: The reason, for the log.
            always: Replace it even when its text is unchanged.
            own_create: Compose it for a response the handler starts itself: without the line.
        """
        async with self._writer_lock():
            conn, view = self._connection(), self.view
            if conn is None or view is None:
                return
            self._let_go_of_not_found()
            tail_view = replace(view, line=None) if own_create else view
            text = compose_tail(tail_view, note=self._note)
            if text == self.tail_sent and not always and not self.tail.strays:
                return
            held_before, echoed_before = len(self.tail.held), self.tail.echoed
            try:
                await self._delete_held(conn)
                await self._create_tail(conn, text)
            except Exception as exc:  # boundary: the next replacement deletes what is held
                logger.warning("Tail not replaced (%s): %s", why, exc)
                logger.debug("Where the tail's replacement failed", exc_info=True)
                return
            self.tail_sent = text
            self._log_tail(why, text, held_before, echoed_before)
            self._log_line_written(why, shown_line(tail_view))

    def _let_go_of_not_found(self) -> None:
        """Let go of every id answered "not found" longer ago than the deadline."""
        now = self.clock()
        for item_id, not_found_at in list(self.tail.held.items()):
            if not_found_at is not None and now - not_found_at > NOT_FOUND_DEADLINE_SECONDS:
                self.tail_deleted(item_id)
                logger.info("Tail id let go: not found %.0f s ago", now - not_found_at)

    async def _delete_held(self, conn: Connection) -> None:
        """Send a delete of every held id, each with its own event id."""
        for item_id in list(self.tail.held):
            event_id = f"tail_delete_{uuid.uuid4().hex}"
            self.tail.deletes[event_id] = item_id
            self.tail.strays.discard(item_id)
            await conn.conversation.item.delete(item_id=item_id, event_id=event_id)

    async def _create_tail(self, conn: Connection, text: str) -> None:
        """Create the tail under a new id of the writer's own."""
        item_id = f"{TAIL_ID_PREFIX}{uuid.uuid4().hex[:24]}"
        self.tail.held[item_id] = None
        self.tail.current, self.tail.echoed = item_id, False
        await conn.conversation.item.create(
            item={
                "id": item_id,
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            }
        )

    # --- logs: counts, versions and timings, never the text -------------------------------------

    def _log_tail(self, why: str, text: str, held_before: int, echoed_before: bool) -> None:
        """Log a tail replacement: its size, its parts, and what was held before it."""
        view = self.view
        if view is None:
            return
        logger.info(
            "Tail replaced (%s): %d chars, about %d tokens; %d message(s); %s; %s; %s; "
            "%d id(s) deleted, the last create %s",
            why,
            len(text),
            tail_tokens(text),
            len(view.messages),
            _now_summary(view, self.clock()),
            "a line shown" if LINE_HEADING in text else "no line",
            "a note" if self._note else "no note",
            held_before,
            "echoed" if echoed_before else "not yet echoed",
        )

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

    def _log_line_written(self, why: str, shown: Line | None) -> None:
        """Log a tail that showed a new line or withdrew one."""
        now = self.clock()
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

    def _log_front_sent(self, why: str, text: str) -> None:
        """Log a front write: its size, and the block's and S's versions and ages."""
        view, now = self.view, self.clock()
        if view is None:
            return
        block = view.block
        logger.info(
            "Instructions sent (%s): %d chars, about %d tokens; block v%d to row %d, %.1f s old; "
            "%s",
            why,
            len(text),
            tail_tokens(text),
            block.version,
            block.top,
            now - block.at,
            _s_summary(view, now),
        )


def _expiry_left(line: Line, now: float) -> str:
    """Return how long a line has to its expiry, for the log."""
    expires_at = line.expires_at
    return "no expiry" if expires_at is None else f"{expires_at - now:.1f} s to its expiry"


def _s_summary(view: View, now: float) -> str:
    """Return S's version, state and age, for the front's log."""
    s = view.s
    if s is None:
        return "no S"
    state = "cleared" if not s.get("text") else "held"
    return f"S v{s_version(s):.3f} {state}, {now - view.s_at:.1f} s old"


def _now_summary(view: View, now: float) -> str:
    """Return "just now"'s version and age, and whether its speaker is shown, for the tail's log."""
    part = view.now
    if part is None:
        return "no just now"
    at = part.value.get("at_mono")
    age_words = f", {now - at:.1f} s old" if is_number(at) else ""
    speaker = ", its speaker shown" if now_speaker(view) else ""
    return f"just now v{part.version}{age_words}{speaker}"
