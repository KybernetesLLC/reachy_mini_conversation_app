"""Speech capability: the replies he is waiting to make, and the one task that asks for them.

The service makes one response at a time, so nobody else sends a `response.create`. Whoever wants
a reply puts a request here, and `send_waiting` sends them one at a time for the session's life.
Before each one goes it waits, in this order:

1. for the output of every tool call, since the service refuses a create while one is owed;
2. for every live response to end;
3. for a tool's follow-up or the nudge, for a newer person's turn to end. It would otherwise read
   that turn's line, and its tail would replace the one the person's reply reads.

Then the tail is written, and the create is sent. Plain requests waiting together become one
reply. An announcement, a thought and the nudge are never merged away.

See: docs/formal/conversation/model.md, docs/formal/conversation-d/model.md
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from reachy_companion.speech.instructions_writer import InstructionsWriter
from reachy_companion.speech.speech_ports import ResponseRequest

from reachy_mini_conversation_app.response_requests import (
    ANNOUNCEMENT,
    is_nudge,
    is_out_of_band,
    thought_id,
)
from reachy_mini_conversation_app.response_tracker import ResponseTracker

logger = logging.getLogger(__name__)

HOLD_SECONDS = 30.0  # the longest a request waits for owed outputs, or for a newer turn's end
REFUSALS_MAX = 5  # a request refused this often is given up
RETRY_SECONDS = 0.5  # after a refusal, before the request is sent again
CLOSED = "the connection closed"  # why a send failed, in the log

MISSED_CALL_NOTE = (
    "You said you would look that up but called no tool. Call the tool you meant now "
    "(web_search for facts from the web) with the person's question."
)

type _Readiness = Literal["go", "wait again", "drop"]


class _Responses(Protocol):
    """The realtime connection's `response`."""

    async def create(self, **request: Any) -> None:  # Any: the service client's own types
        """Ask for a response."""


class _Items(Protocol):
    """The realtime connection's `conversation.item`."""

    async def create(self, *, item: Any) -> None:  # Any: the service client's own dict type
        """Add an item to the talk."""


class _Conversation(Protocol):
    """The realtime connection's `conversation`."""

    @property
    def item(self) -> _Items:
        """What adds its items."""


class ReplyConnection(Protocol):
    """A realtime connection, as far as the queue uses it."""

    @property
    def response(self) -> _Responses:
        """What asks for a response."""

    @property
    def conversation(self) -> _Conversation:
        """The talk."""


@dataclass
class _Outgoing:
    """The request being sent.

    Attributes:
        request: What `response.create` is given.
        announcement: An announcement's text, until its request is put back in the queue.
        is_announced: Whether the text is in the talk.
        refusals: How often the service refused the create.
    """

    request: ResponseRequest
    announcement: str | None
    is_announced: bool = False
    refusals: int = 0


class ReplyQueue:
    """The requests waiting to be sent, and what holds them back, on the handler's loop."""

    def __init__(
        self,
        tracker: ResponseTracker,
        writer: InstructionsWriter,
        *,
        connection: Callable[[], ReplyConnection | None],
        give_up_thought: Callable[[str], None],
    ) -> None:
        """Start with nothing waiting and nothing owed.

        Args:
            tracker: The responses being made, which a request waits for.
            writer: Writes the tail before each create.
            connection: Returns the realtime connection, or None while there is none.
            give_up_thought: Told the id of a thought whose request was not answered.
        """
        self._tracker = tracker
        self._writer = writer
        self._connection = connection
        self._give_up_thought = give_up_thought
        self._waiting: asyncio.Queue[ResponseRequest] = asyncio.Queue()
        self._creates_sent = 0  # this session
        self._owed_outputs: set[str] = set()  # the calls whose output is not yet sent
        self._none_owed = asyncio.Event()
        self._none_owed.set()
        # A tool's follow-up is waiting here, or is the live response.
        self._is_follow_up_waiting = False
        self._is_follow_up_live = False
        # The newest person's turn whose end has not been seen.
        self._open_turn: str | None = None
        self._turn_ended = asyncio.Event()
        self._turn_ended.set()
        self._is_reply_cut = False  # the open turn cut his reply mid-way
        self._is_refusal_recovered = False  # once a person's turn
        self._did_turn_begin_owing = False  # the turn began while an output was owed

    @property
    def is_empty(self) -> bool:
        """Whether nothing waits to be sent."""
        return self._waiting.empty()

    @property
    def open_turn(self) -> str | None:
        """The item of the newest person's turn whose end has not been seen."""
        return self._open_turn

    @property
    def is_follow_up_live(self) -> bool:
        """Whether the response being made is a tool's follow-up.

        It stays true after a follow-up whose done was lost, to the next in-band done.
        """
        return self._is_follow_up_live

    @property
    def creates_sent(self) -> int:
        """How many creates this session has sent."""
        return self._creates_sent

    def session_opened(self) -> int:
        """Forget what belongs to the last session; return how many requests were dropped.

        Its queued announcement is dropped too: the companion's speaker says it again when it
        sees the gap, so a kept one would be voiced twice.
        """
        self._owed_outputs.clear()
        self._none_owed.set()
        self._is_reply_cut = False
        self._is_follow_up_waiting = self._is_follow_up_live = False
        self._open_turn = None
        self._turn_ended.set()
        self._creates_sent = 0
        return self.drop_waiting()

    # --- asking for a reply -----------------------------------------------------------------

    def ask(self, request: ResponseRequest | None = None) -> None:
        """Queue a request; with none given, a plain one."""
        self._waiting.put_nowait({} if request is None else request)

    def ask_unless_busy(self, *, is_user_speaking: bool) -> bool:
        """Queue a plain request if the moment is still quiet; return whether it was queued."""
        if not self._tracker.is_idle or not self.is_empty or is_user_speaking:
            logger.info("Reply after a note not asked: the moment passed")
            return False
        self.ask()
        return True

    def ask_follow_up(self, tool_name: str) -> None:
        """Queue the reply that speaks a tool's result."""
        self._is_follow_up_waiting = True
        logger.info("follow-up reply queued after %s", tool_name)
        self.ask()

    def ask_after_refusal(self) -> bool:
        """Ask again for a reply the service refused over a tool output still owed.

        The request waits here for the output, and merges with the tool's own follow-up. An
        output that was owed when the person's turn began counts, as it can land before the
        refusal. Once a turn: past a lost output, every retry would be refused again.

        Returns:
            Whether a reply is on its way, so that the refusal is no error to show.
        """
        if self._is_follow_up_live or not self.is_empty:
            logger.info("a reply the server refused: a reply is already on its way")
            return True
        if not (self._owed_outputs or self._did_turn_begin_owing):
            logger.info("a reply the server refused with no tool output owed here: not retried")
            return False
        if self._is_refusal_recovered:
            logger.info("a reply the server refused again this turn: not retried")
            return False
        self._is_refusal_recovered = True
        logger.info(
            "a reply the server refused while tool outputs were owed: sending it once they are in"
        )
        self.ask()
        return True

    def ask_for_cut_reply(self) -> None:
        """Ask again for his reply if the turn that cut it mid-way proved empty."""
        if self._is_reply_cut:
            self._is_reply_cut = False
            logger.info("an empty turn cut his reply mid-way: replying again")
            self.ask()

    def drop_waiting(self) -> int:
        """Drop every request not yet sent; return how many there were."""
        dropped = 0
        while not self._waiting.empty():
            self._waiting.get_nowait()
            dropped += 1
        return dropped

    # --- what happens in the talk -----------------------------------------------------------

    def speech_started(self, item: str | None, *, is_reply_cut: bool) -> None:
        """Open a person's turn.

        Args:
            item: The turn's item; without one, no turn is held for.
            is_reply_cut: Whether the turn cut his reply mid-way.
        """
        self._is_refusal_recovered = False
        self._did_turn_begin_owing = bool(self._owed_outputs)
        self._is_reply_cut = is_reply_cut
        self._open_turn = item or None
        if self._open_turn is None:
            self._turn_ended.set()
        else:
            self._turn_ended.clear()

    def transcript_came(self) -> None:
        """Note that the person's turn has words: his cut reply is not asked for again."""
        self._is_reply_cut = False

    def end_turn(self, item: str | None) -> None:
        """End the open turn if it is this item's: it proved empty, or its reply is over."""
        if item and item == self._open_turn:
            self._open_turn = None
            self._turn_ended.set()

    def response_created(self, *, in_band: bool) -> None:
        """Take a response's start: in the talk, it is the follow-up that was waiting."""
        self._is_reply_cut = False
        if self._is_follow_up_waiting and in_band:
            self._is_follow_up_waiting, self._is_follow_up_live = False, True

    def in_band_done(self) -> None:
        """Take the done of a response in the talk: no follow-up is live."""
        self._is_follow_up_live = False

    def owe_output(self, call_id: str) -> None:
        """Hold in-band requests until this call's output is settled."""
        self._owed_outputs.add(call_id)
        self._none_owed.clear()

    def settle_output(self, call_id: str) -> None:
        """Stop holding requests for a call whose output was sent, or never will be."""
        self._owed_outputs.discard(call_id)
        if not self._owed_outputs:
            self._none_owed.set()

    # --- the sender -------------------------------------------------------------------------

    async def send_waiting(self) -> None:
        """Send the waiting requests one at a time, for the session's life."""
        while self._connection() is not None:
            try:
                request = await self._waiting.get()
            except asyncio.CancelledError:
                return
            self._merge_on_taking(request)
            announcement = request.pop(ANNOUNCEMENT, None)
            outgoing = _Outgoing(request, None if announcement is None else str(announcement))
            answered = await self._send(outgoing)
            thought = thought_id(request)
            if not answered and thought:
                self._give_up_thought(thought)

    def _merge_on_taking(self, request: ResponseRequest) -> None:
        """Merge the waiting requests that this request's reply answers too."""
        if not request:
            self._merge_waiting(
                keep=lambda waiting: bool(waiting.get(ANNOUNCEMENT))
                or thought_id(waiting) is not None
                or is_nudge(waiting)
            )
        elif is_nudge(request):
            self._merge_waiting(keep=bool)

    def _merge_waiting(
        self,
        keep: Callable[[ResponseRequest], bool],
        front: ResponseRequest | None = None,
    ) -> int:
        """Drop the waiting requests that merge into the one being sent.

        Args:
            keep: Whether a waiting request stays; the rest keep their order.
            front: A request to put before them.

        Returns:
            How many were merged.
        """
        kept: list[ResponseRequest] = [] if front is None else [front]
        merged = 0
        while not self._waiting.empty():
            waiting = self._waiting.get_nowait()
            if keep(waiting):
                kept.append(waiting)
            else:
                merged += 1
        for waiting in kept:
            self._waiting.put_nowait(waiting)
        if merged:
            logger.info(
                "response.create: merged %d queued create(s) into the one being sent", merged
            )
        return merged

    async def _send(self, outgoing: _Outgoing) -> bool:
        """Send one request once it may go, and again if refused; return whether it was answered."""
        while self._connection() is not None and outgoing.refusals < REFUSALS_MAX:
            readiness = await self._wait_until_ready(outgoing)
            if readiness == "wait again":
                continue
            if readiness == "drop":
                return False
            connection = await self._create(outgoing)
            if connection is None:
                return False
            if not await self._tracker.wait_answer():
                return await self._wait_for_end(connection)
            if not self._may_retry(outgoing):
                return False
            await asyncio.sleep(RETRY_SECONDS)
        return False

    async def _wait_until_ready(self, outgoing: _Outgoing) -> _Readiness:
        """Wait for what holds a request back, and write its tail."""
        if await self._wait_for_owed_outputs(outgoing.request):
            self._merge_on_release(outgoing)
        if await self._tracker.wait_all_ended():
            logger.info("Timed out waiting for previous response to finish; forcing ahead")
        if not outgoing.announcement:
            readiness = await self._wait_for_newer_turn(outgoing.request)
            if readiness != "go":
                return readiness
        if self._connection() is None or not await self._write_tail(outgoing.request):
            return "drop"
        return "go"

    async def _wait_for_owed_outputs(self, request: ResponseRequest) -> bool:
        """Hold an in-band request until no tool output is owed; return whether it was held."""
        if self._none_owed.is_set() or is_out_of_band(request):
            return False
        logger.info(
            "response.create deferred: %d function call output(s) owed", len(self._owed_outputs)
        )
        try:
            await asyncio.wait_for(self._none_owed.wait(), timeout=HOLD_SECONDS)
        except TimeoutError:
            logger.warning(
                "Function call outputs still owed after %.0f s; sending response.create",
                HOLD_SECONDS,
            )
            return True
        logger.info("response.create released: function call outputs sent")
        return True

    def _merge_on_release(self, outgoing: _Outgoing) -> None:
        """Merge the tool's follow-up, queued just before the outputs were settled.

        A plain request and the nudge answer it. An announcement goes back behind it, so that
        the follow-up answers first and the announcement is a reply of its own.
        """
        if is_nudge(outgoing.request):
            self._merge_waiting(keep=bool)
        if outgoing.request:
            return
        if self._merge_waiting(keep=bool) and outgoing.announcement:
            logger.info("Announcement waits for the tool's follow-up reply")
            self._merge_waiting(keep=bool, front={ANNOUNCEMENT: outgoing.announcement})
            outgoing.announcement = None

    async def _wait_for_newer_turn(self, request: ResponseRequest) -> _Readiness:
        """Hold a tool's follow-up or the nudge while a newer person's turn is open.

        After the hold the request waits again from the start, as the turn's end may bring its
        reply. A follow-up is dropped when that reply was made: it carried the tool's answer. A
        turn that proved empty makes no reply, so its follow-up still goes; the nudge always
        does. A turn whose end is not seen in HOLD_SECONDS is ended here.
        """
        turn = self._open_turn
        nudge = is_nudge(request)
        if turn is None or not (nudge or (not request and self._is_follow_up_waiting)):
            return "go"
        logger.info(
            "%s held: a newer turn is open", "missed-call nudge" if nudge else "tool follow-up"
        )
        try:
            await asyncio.wait_for(self._turn_ended.wait(), timeout=HOLD_SECONDS)
        except TimeoutError:
            logger.warning(
                "tool follow-up: the newer turn's end not seen in %.0f s; ending it as forced",
                HOLD_SECONDS,
            )
            self._writer.turn_ended(turn)
            self.end_turn(turn)
            await self._writer.at_done()  # withdraws the turn's line
        if nudge:
            logger.info("missed-call nudge released: the newer turn ended")
            return "wait again"
        if not self._is_follow_up_waiting:
            logger.info("tool follow-up dropped: the newer turn's reply carried the tool's answer")
            return "drop"
        logger.info("tool follow-up released: the newer turn ended")
        return "wait again"

    async def _write_tail(self, request: ResponseRequest) -> bool:
        """Write the tail an in-band request's reply reads; return whether the request may go.

        The nudge's tail carries its note. With no tail to write yet the note could not reach
        him, so the nudge is dropped.
        """
        if is_out_of_band(request):
            return True
        nudge = is_nudge(request)
        written = await self._writer.before_own_create(note=MISSED_CALL_NOTE if nudge else None)
        if nudge and not written:
            logger.warning("missed-call nudge dropped: no instructions sent yet")
            return False
        return True

    async def _create(self, outgoing: _Outgoing) -> ReplyConnection | None:
        """Send the create, after an announcement's text.

        Returns:
            The connection it went on, or None if it failed.
        """
        if outgoing.announcement and not outgoing.is_announced:
            if not await _add_announcement(self._connection(), outgoing.announcement):
                return None
            outgoing.is_announced = True
        self._tracker.expect_answer()
        connection = self._connection()
        if connection is None:
            logger.info("_response_sender_loop: send failed: %s", CLOSED)
            return None
        try:
            await connection.response.create(**outgoing.request)
        except Exception as error:  # boundary: a request is lost, and the sender goes on
            logger.info("_response_sender_loop: send failed: %s", error)
            logger.debug("Where the create failed", exc_info=True)
            return None
        self._creates_sent += 1
        logger.info(
            "response.create sent (%s, attempt %d)", self._kind(outgoing), outgoing.refusals + 1
        )
        return connection

    def _kind(self, outgoing: _Outgoing) -> str:
        """Return what kind of create is being sent, for its log line."""
        if is_out_of_band(outgoing.request):
            return "thought" if thought_id(outgoing.request) else "filler"
        if is_nudge(outgoing.request):
            return "nudge"
        if outgoing.is_announced:
            return "announcement"
        return "follow-up" if self._is_follow_up_waiting else "plain"

    def _may_retry(self, outgoing: _Outgoing) -> bool:
        """Count a refusal; return whether the request is sent again."""
        outgoing.refusals += 1
        if outgoing.refusals >= REFUSALS_MAX:
            logger.info("response.create rejected %d times; giving up", outgoing.refusals)
            return False
        logger.info(
            "response.create was rejected; retrying (%d/%d)", outgoing.refusals, REFUSALS_MAX
        )
        return True

    async def _wait_for_end(self, connection: ReplyConnection) -> bool:
        """Wait for the response just created to end; return whether its own done came."""
        forced = await self._tracker.wait_all_ended()
        if self._connection() is not connection:
            logger.info("The session ended before this create's response.done (a reconnect)")
            return False
        if forced:
            logger.info("Timed out waiting for response.done; assuming response completed")
            return False
        return True


async def _add_announcement(connection: ReplyConnection | None, text: str) -> bool:
    """Add an announcement's text to the talk as a user item; return whether it was added."""
    if connection is None:
        logger.warning("Announcement dropped: its item could not be added (%s)", CLOSED)
        return False
    item = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": text}],
    }
    try:
        await connection.conversation.item.create(item=item)
    except Exception as error:  # boundary: this announcement is dropped, and the sender goes on
        logger.warning("Announcement dropped: its item could not be added (%s)", error)
        logger.debug("Where the announcement's item failed", exc_info=True)
        return False
    return True
