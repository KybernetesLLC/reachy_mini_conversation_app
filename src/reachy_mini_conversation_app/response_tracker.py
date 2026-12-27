"""Speech capability: the responses the service is making, and what became of each.

The service makes one response at a time, but its `response.done` can be lost. So each response is
kept by its id with a deadline of its own, and only the one that is overdue is ended without its
done: another reply still running is still waited for. The tracker also holds the answer to the
last create (it started a response, or was refused), and which response was interrupted.

At every end of an in-band response the order is the same. The tail is written, the person's turn
that the response answered ends, and only then does the response end: a create waiting on it could
otherwise go before the tail is written.

See: docs/formal/conversation/model.md
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from reachy_companion.speech.instructions_writer import InstructionsWriter

logger = logging.getLogger(__name__)

RESPONSE_DEADLINE_SECONDS = 30.0  # the longest a response is waited for, from its created event
FORCED_KEPT = 32  # how many responses ended without their done are remembered


@dataclass
class _LiveResponse:
    """A response created and not yet ended.

    Attributes:
        heard_item: The person's item heard last when it was created: the turn it belongs to.
        deadline: When it is overdue (monotonic seconds).
        is_in_band: Whether it is part of the talk, and not a filler or a thought's reply.
        ended: Set when it ends, however it ends.
        is_done_seen: Whether its own done ended it.
        answers_heard_item: Whether it answers `heard_item`, rather than speaks unasked.
    """

    heard_item: str | None
    deadline: float
    is_in_band: bool
    ended: asyncio.Event = field(default_factory=asyncio.Event)
    is_done_seen: bool = False
    answers_heard_item: bool = False


class ResponseTracker:
    """The responses the service is making, by id, on the handler's loop."""

    def __init__(
        self,
        writer: InstructionsWriter,
        *,
        end_turn: Callable[[str | None], None],
    ) -> None:
        """Start with no response.

        Args:
            writer: Writes the tail at a reply's done.
            end_turn: Told the person's item whose turn has ended with a response.
        """
        self._writer = writer
        self._end_turn = end_turn
        self._live: dict[str | None, _LiveResponse] = {}
        self._forced: deque[str | None] = deque(maxlen=FORCED_KEPT)
        self._all_ended = asyncio.Event()
        self._all_ended.set()
        self._create_answered = asyncio.Event()  # the last create started or was refused
        self._is_create_refused = False
        self._latest_id: str | None = None
        self._interrupted_id: str | None = None
        # From an interrupt to the next created, all sound is the interrupted reply's rest.
        self._is_dropping_sound = False
        self._dropped_deltas = 0

    @property
    def is_idle(self) -> bool:
        """Whether no response is being made."""
        return self._all_ended.is_set()

    # --- the service's events ---------------------------------------------------------------

    def created(self, response_id: str | None, *, heard_item: str | None, in_band: bool) -> None:
        """Track a response from its created event.

        The service emits it only once the last response is over, so one still tracked here lost
        its done: it ends now.

        Args:
            response_id: The response's id.
            heard_item: The person's item heard last.
            in_band: Whether the response is part of the talk.
        """
        self._is_dropping_sound = False
        self._latest_id = response_id
        for older in [live_id for live_id in self._live if live_id != response_id]:
            logger.info("Response %s ended at a newer response.created: its done was lost", older)
            if self._live[older].is_in_band:
                self._end_turn(self._live[older].heard_item)
            self._end(older, is_done_seen=False)
        self._live[response_id] = _LiveResponse(
            heard_item, time.monotonic() + RESPONSE_DEADLINE_SECONDS, in_band
        )
        self._all_ended.clear()
        self._create_answered.set()

    def mark_answer(
        self,
        response_id: str | None,
        *,
        is_follow_up: bool,
        is_nudge: bool,
        is_first_since_transcript: bool,
    ) -> None:
        """Mark a new in-band response that answers the heard item.

        His own reply answers it, and so do a tool's follow-up and the nudge.

        Args:
            response_id: The response's id.
            is_follow_up: Whether it is a tool's follow-up.
            is_nudge: Whether it is the missed-call nudge.
            is_first_since_transcript: Whether it is the first since the person's transcript.
        """
        live = self._live.get(response_id)
        if live is not None and live.is_in_band and live.heard_item is not None:
            live.answers_heard_item = is_follow_up or is_nudge or is_first_since_transcript

    def answered_item(self, response_id: str | None) -> str | None:
        """Return the person's item a live response answers, or None if it answers none."""
        live = self._live.get(response_id)
        return live.heard_item if live is not None and live.answers_heard_item else None

    async def done(self, response_id: str | None, *, in_band: bool) -> None:
        """End a response at its own done.

        Args:
            response_id: The response's id.
            in_band: Whether it is part of the talk; the tail is written for no other.
        """
        if in_band:
            await self._writer.at_done()
            live = self._live.get(response_id)
            if live is not None:
                self._end_turn(live.heard_item)
        self._end(response_id, is_done_seen=True)
        self._create_answered.set()

    def _end(self, response_id: str | None, *, is_done_seen: bool) -> None:
        """End one response, and wake who waits for it and, with none left, for them all."""
        live = self._live.pop(response_id, None)
        if live is not None:
            live.is_done_seen = is_done_seen
            live.ended.set()
            if not is_done_seen:
                self._forced.append(response_id)
        if not self._live:
            self._all_ended.set()

    def clear(self) -> None:
        """Forget every response of a session that ended: none of their dones will come."""
        for live in self._live.values():
            live.ended.set()
        self._live.clear()
        self._forced.clear()
        self._all_ended.set()

    # --- waiting for an end -----------------------------------------------------------------

    async def wait_all_ended(self) -> bool:
        """Wait until no response is being made; return whether any had to be ended here."""
        forced = False
        while self._live and not self._all_ended.is_set():
            first_deadline = min(live.deadline for live in self._live.values())
            try:
                await asyncio.wait_for(
                    self._all_ended.wait(), timeout=max(0.0, first_deadline - time.monotonic())
                )
            except TimeoutError:
                forced = await self._end_overdue() or forced
        return forced

    async def _end_overdue(self) -> bool:
        """End every response past its deadline; return whether there was one."""
        now = time.monotonic()
        overdue = [live_id for live_id, live in self._live.items() if live.deadline <= now]
        for live_id in overdue:
            await self._force(live_id)
        return bool(overdue)

    async def _force(self, response_id: str | None) -> None:
        """End one overdue response as its done would have, and no other."""
        live = self._live.get(response_id)
        if live is None:
            return
        logger.info(
            "Response %s overdue (turn %s): its done was not seen; ending it alone",
            response_id,
            live.heard_item,
        )
        if live.is_in_band:
            await self._writer.at_done()
            self._end_turn(live.heard_item)
        self._end(response_id, is_done_seen=False)

    async def wait_own_done(self, response_id: str | None) -> bool:
        """Wait for one response's end, to its deadline; return whether its own done came.

        A tool's output waits here before it is sent. The wait ends no response.

        Args:
            response_id: The response that called the tool; with None, all of them.
        """
        if response_id is None:
            return await self._wait_idle()
        live = self._live.get(response_id)
        if live is None:
            return response_id not in self._forced
        try:
            await asyncio.wait_for(
                live.ended.wait(), timeout=max(0.0, live.deadline - time.monotonic())
            )
        except TimeoutError:
            return False
        return live.is_done_seen

    async def _wait_idle(self) -> bool:
        """Wait until no response is being made; return whether that came in time."""
        if self._all_ended.is_set():
            return True
        try:
            await asyncio.wait_for(self._all_ended.wait(), timeout=RESPONSE_DEADLINE_SECONDS)
        except TimeoutError:
            return False
        return True

    # --- the answer to a create -------------------------------------------------------------

    def expect_answer(self) -> None:
        """Clear the answer to the last create, just before the next one is sent."""
        self._is_create_refused = False
        self._create_answered.clear()

    def create_refused(self) -> None:
        """Take the service's refusal of a create: another response is active."""
        self._is_create_refused = True
        self._create_answered.set()

    def error_came(self) -> None:
        """Stop the wait for an answer: any other error may be the create's."""
        self._create_answered.set()

    async def wait_answer(self) -> bool:
        """Wait for the answer to the create just sent; return whether it was refused."""
        try:
            await asyncio.wait_for(self._create_answered.wait(), timeout=RESPONSE_DEADLINE_SECONDS)
        except TimeoutError:
            logger.info("Timed out waiting for response.created or response rejection")
        return self._is_create_refused

    # --- an interrupt -----------------------------------------------------------------------

    def interrupt(self) -> None:
        """Mark the latest response, live or over, as interrupted: nothing more follows it."""
        self._interrupted_id = self._latest_id

    def was_interrupted(self, response_id: str | None) -> bool:
        """Return whether a response was the one interrupted."""
        return response_id is not None and response_id == self._interrupted_id

    def drop_rest(self) -> None:
        """Drop the sound of the response being cancelled, until the next one is created."""
        self._is_dropping_sound = True
        logger.info("interrupt: cancelling response %s", self._latest_id)

    def drops_sound(self) -> bool:
        """Take a piece of sound: return whether it is the interrupted reply's, and count it."""
        if self._is_dropping_sound:
            self._dropped_deltas += 1
        return self._is_dropping_sound

    def log_dropped_sound(self) -> None:
        """Log, at a done, how much of an interrupted reply was dropped."""
        if not self._is_dropping_sound:
            return
        logger.info(
            "interrupt: dropped %d audio deltas of the cancelled response", self._dropped_deltas
        )
        self._dropped_deltas = 0
