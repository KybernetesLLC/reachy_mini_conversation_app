"""Speech capability: the parts he is told, as they have arrived, and what one session takes.

The companion publishes what he is told as named, versioned parts. `Parts` is the record of the
newest of each. `View` is what one realtime session has taken from that record: the front and the
tail are composed from it and from nothing else.

`take` and the readers below it are pure. A value that is not what its part should hold is read as
no part, so a malformed one never reaches him.

See: docs/formal/conversation-d
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from reachy_companion.base.numeric import is_number

BLOCK_PART = "block"
SUMMARY_PART = "summary"
MESSAGES_PART = "messages"
MEMORIES_PART = "memories"
NOW_PART = "now"
LINE_PART = "line"
# A part's value is JSON as the companion sent it: each field is checked where it is read.
type JsonFields = Mapping[str, Any]
NO_VERSION = float("-inf")  # older than any S


@dataclass(frozen=True)
class Part:
    """One part's latest version.

    Attributes:
        name: The part's name.
        version: Its version; a higher one is newer.
        value: What it holds; None is a clear.
        session: The memory_read_at of the session it was built for (monotonic seconds), or None.
        expires_at: Its expiry (monotonic seconds), or None.
    """

    name: str
    version: int
    value: Any  # JSON, or None
    session: float | None
    expires_at: float | None


@dataclass(frozen=True)
class Parts:
    """The record of the parts held.

    Attributes:
        held: The newest version of each part, by name.
        floor: The last snapshot's version; a part at or under it is old.
        epoch: The id of the companion process the parts are from, or None before a snapshot.
    """

    held: dict[str, Part]
    floor: int = 0
    epoch: str | None = None


@dataclass(frozen=True)
class Block:
    """The session block he is told.

    Attributes:
        text: The block as he reads it.
        top: The highest turn row it holds.
        through: The drop or trim item it was bounded for, or None.
        s: The S it is cut at, or None.
        version: Its part's version; 0 is the file read at the session's open.
        at: When it was taken (monotonic seconds).
        catch_up: The bound the companion marked as a reconnect's catch-up, or None.
    """

    text: str
    top: int
    through: str | None
    s: JsonFields | None
    version: int
    at: float
    catch_up: int | None = None


@dataclass(frozen=True)
class Now:
    """The "now" part as taken.

    Attributes:
        value: What is true just now, by field.
        version: The part's version.
        expires_at: Its expiry (monotonic seconds), or None.
    """

    value: JsonFields
    version: int
    expires_at: float | None


@dataclass(frozen=True)
class Line:
    """The moment thinker's line, from the "line" part as taken.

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
    """What one realtime session's front and tail are composed from.

    Attributes:
        base: The profile's instructions.
        session: The session's memory_read_at (monotonic seconds), or None.
        block: The session block.
        s: S, or None.
        s_at: When S was taken (monotonic seconds).
        messages: The lines of the recent text messages he answered.
        now: What is true just now, or None.
        line: The moment thinker's line, or None.
        memories: The lines of the tail's memories.
        open_item: The person's item whose transcript has not ended, or None.
        heard: The heard item at that turn's speech_started: the item a line must be keyed by.
    """

    base: str
    session: float | None
    block: Block
    s: JsonFields | None
    s_at: float
    messages: tuple[str, ...] = ()
    now: Now | None = None
    line: Line | None = None
    memories: tuple[str, ...] = ()
    open_item: str | None = None
    heard: str | None = None


def new_view(
    session: float | None,
    base: str,
    held: Mapping[str, Part],
    *,
    text: str,
    header: JsonFields,
    now: float,
) -> View:
    """Return the view a session opens with.

    Args:
        session: The session's memory_read_at (monotonic seconds).
        base: The profile's instructions.
        held: The parts held, by name.
        text: The session block as read from its file.
        header: That file's header: the block's top row and the S it is cut at.
        now: The time of the open (monotonic seconds).
    """
    block = Block(text, _row(header.get("top")), None, _s_record(header.get("s")), 0, now)
    view, _ = take(View(base, session, block, block.s, now), held, now)
    return view


def take(view: View, held: Mapping[str, Part], now: float) -> tuple[View, list[str]]:
    """Return the view after the parts held changed, and the reasons the front goes at once.

    The block part is taken only when it is this session's and newer than the block held. S is
    the newest, by its own version, of the S held, the block's and the "summary" part's, so an
    older S never replaces a newer one and a clear is never undone.

    Args:
        view: The view before the change.
        held: The parts held, by name.
        now: The time of the take (monotonic seconds).

    Returns:
        The new view, and why the front goes at once: a drop's block, the catch-up, or S joined
        or cleared. No reasons means the front waits for its next write.
    """
    reasons: list[str] = []
    block, block_reason = _newer_block(view, held.get(BLOCK_PART), now)
    if block_reason:
        reasons.append(block_reason)
    s, s_at = view.s, view.s_at
    summary = held.get(SUMMARY_PART)
    for candidate in (block.s, _s_record(summary.value if summary is not None else None)):
        if candidate is not None and s_version(candidate) > s_version(s):
            s, s_at = candidate, now
    if s is not view.s:
        reasons.append("S joined" if s is not None and s.get("text") else "S cleared")
    taken = replace(
        view,
        block=block,
        s=s,
        s_at=s_at,
        messages=part_messages(held.get(MESSAGES_PART)),
        now=part_now(held.get(NOW_PART), now),
        line=newest_line(view.line, held, now),
        memories=part_memories(held.get(MEMORIES_PART), view.session),
    )
    return taken, reasons


def _newer_block(view: View, part: Part | None, now: float) -> tuple[Block, str | None]:
    """Return the block to hold after a block part came, and why the front goes at once, if so."""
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


def part_block(part: Part, at: float) -> Block | None:
    """Return the block a "block" part taken at `at` holds, or None for a value that is not one."""
    value = part.value
    if not isinstance(value, dict) or not isinstance(value.get("text"), str):
        return None
    through = value.get("through")
    return Block(
        value["text"],
        _row(value.get("top")),
        through if isinstance(through, str) and through else None,
        _s_record(value.get("s")),
        part.version,
        at,
        value["catch_up"] if _row(value.get("catch_up")) else None,
    )


def _row(raw: object) -> int:
    """Return a turn row number, or 0 for a value that is not one."""
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else 0


def _s_record(raw: object) -> JsonFields | None:
    """Return an S record (its text, version and cut), or None for a value that is not one."""
    return raw if isinstance(raw, dict) and is_number(raw.get("version")) else None


def s_version(s: JsonFields | None) -> float:
    """Return S's own version; no S is older than any."""
    return float(s["version"]) if s is not None else NO_VERSION


def part_messages(part: Part | None) -> tuple[str, ...]:
    """Return the lines of a part whose value is a list of them; none for a clear or no part."""
    if part is None or not isinstance(part.value, list):
        return ()
    return tuple(line for line in part.value if isinstance(line, str) and line.strip())


def part_now(part: Part | None, at: float) -> Now | None:
    """Return the "now" part, or None for no part, a clear, a bad value or one expired at `at`."""
    if part is None or not isinstance(part.value, dict) or _is_expired(part, at):
        return None
    return Now(part.value, part.version, part.expires_at)


def _is_expired(part: Part, at: float) -> bool:
    return part.expires_at is not None and part.expires_at <= at


def newest_line(before: Line | None, held: Mapping[str, Part], now: float) -> Line | None:
    """Return the line held now, or None; a version already taken keeps its arrival time.

    Args:
        before: The line taken before, or None.
        held: The parts held, by name.
        now: The time of the take (monotonic seconds).
    """
    line = part_line(held.get(LINE_PART), now)
    if line is not None and before is not None and line.version == before.version:
        return before
    return line


def part_line(part: Part | None, at: float) -> Line | None:
    """Return the "line" part, or None for no part, a clear, a bad value or one expired at `at`."""
    if part is None or not isinstance(part.value, dict) or _is_expired(part, at):
        return None
    item, text, call = (part.value.get(key) for key in ("item", "text", "call"))
    if not isinstance(item, str) or not item or not isinstance(text, str) or not text.strip():
        return None
    call_number = call if isinstance(call, int) and not isinstance(call, bool) else 0
    return Line(item, call_number, text.strip(), part.version, part.expires_at, at)


def part_memories(part: Part | None, session: float | None) -> tuple[str, ...]:
    """Return the lines of the "memories" part; none unless it was looked up for this session.

    One talk's memories never reach the next.
    """
    if part is None or session is None or part.session != session:
        return ()
    return part_messages(part)
