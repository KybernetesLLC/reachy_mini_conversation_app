"""The response tracker: each response ends once, by its own done or alone when it is overdue."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest
from speech_parts_support import in_instant_time, settle

from reachy_mini_conversation_app.response_tracker import (
    RESPONSE_DEADLINE_SECONDS,
    ResponseTracker,
)


class _Tracked:
    """A tracker, and the order of what it told the writer and the queue."""

    def __init__(self) -> None:
        self.told: list[str] = []
        self.write_seconds = 0.0
        self.tracker = ResponseTracker(self, end_turn=self._end_turn)  # type: ignore[arg-type]

    def created(self, response_id: str, item: str | None = None, *, in_band: bool = True) -> None:
        """Take a response's created event, in a turn of its own if no item is named."""
        self.tracker.created(
            response_id, heard_item=item or f"turn of {response_id}", in_band=in_band
        )

    async def at_done(self) -> None:
        """Take the done write, in the writer's place."""
        await asyncio.sleep(self.write_seconds)
        self.told.append(f"tail written, idle {self.tracker.is_idle}")

    def _end_turn(self, item: str | None) -> None:
        self.told.append(f"{item} ended, idle {self.tracker.is_idle}")


WROTE = "tail written, idle False"


# --- an end ------------------------------------------------------------------------------------


@in_instant_time
async def test_a_normal_done_writes_then_sets_the_done_event() -> None:
    """The write goes first, then the turn ends: a create waiting on the event goes after both."""
    talk = _Tracked()
    talk.created("r1")
    assert not talk.tracker.is_idle

    await talk.tracker.done("r1", in_band=True)

    assert talk.told == [WROTE, "turn of r1 ended, idle False"]
    assert talk.tracker.is_idle
    assert await talk.tracker.wait_own_done("r1")


@in_instant_time
async def test_a_done_out_of_band_writes_nothing_and_ends_no_turn() -> None:
    talk = _Tracked()
    talk.created("filler", in_band=False)

    await talk.tracker.done("filler", in_band=False)

    assert talk.told == []
    assert talk.tracker.is_idle


@in_instant_time
async def test_a_lost_done_ends_at_the_next_created(caplog: Any) -> None:
    """The service makes one response at a time, so a newer one means that the older is over."""
    caplog.set_level(logging.INFO)
    talk = _Tracked()
    talk.created("r1")

    talk.created("r2")

    assert "Response r1 ended at a newer response.created: its done was lost" in caplog.messages
    assert talk.told == ["turn of r1 ended, idle False"]  # no write: r2's reply reads the tail
    assert not talk.tracker.is_idle
    await talk.tracker.done("r2", in_band=True)
    assert talk.tracker.is_idle


@in_instant_time
async def test_a_newer_response_created_ends_the_older_replys_turn() -> None:
    """A response outside the talk belongs to no turn, so its end ends none."""
    talk = _Tracked()
    talk.created("filler", "i2", in_band=False)
    talk.created("r2", "i2")
    assert talk.told == []

    talk.created("r3", "i2")

    assert talk.told == ["i2 ended, idle False"]


@in_instant_time
async def test_a_newer_reply_done_leaves_nothing_tracked() -> None:
    talk = _Tracked()
    talk.created("r1")
    talk.created("r2")

    await talk.tracker.done("r2", in_band=True)

    assert talk.tracker.is_idle
    assert not await talk.tracker.wait_all_ended()


# --- an overdue response -----------------------------------------------------------------------


@in_instant_time
async def test_an_overdue_done_is_forced_before_the_next_create(caplog: Any) -> None:
    """Whoever waits for all of them ends the overdue one, as its done would have."""
    caplog.set_level(logging.INFO)
    talk = _Tracked()
    talk.created("r1")
    waiting = asyncio.create_task(talk.tracker.wait_all_ended())

    await asyncio.sleep(RESPONSE_DEADLINE_SECONDS - 1)
    assert not waiting.done()
    await asyncio.sleep(1.1)

    assert waiting.result()
    assert talk.told == [WROTE, "turn of r1 ended, idle False"]
    assert (
        "Response r1 overdue (turn turn of r1): its done was not seen; ending it alone"
        in caplog.messages
    )
    assert not await talk.tracker.wait_own_done("r1")


@in_instant_time
async def test_the_forced_path_writes_only_for_an_in_band_response() -> None:
    talk = _Tracked()
    talk.created("thought", in_band=False)

    assert await talk.tracker.wait_all_ended()

    assert talk.told == []
    assert talk.tracker.is_idle


@in_instant_time
async def test_a_done_that_comes_while_the_overdue_one_is_written_ends_it_once() -> None:
    talk = _Tracked()
    talk.write_seconds = 1.0
    talk.created("r1")
    waiting = asyncio.create_task(talk.tracker.wait_all_ended())
    await asyncio.sleep(RESPONSE_DEADLINE_SECONDS + 0.5)

    await talk.tracker.done("r1", in_band=True)
    await settle()

    assert waiting.done()
    assert talk.tracker.is_idle


@in_instant_time
async def test_a_newer_response_is_waited_for_to_its_own_deadline() -> None:
    """Only the overdue response is ended: a reply created since still runs."""
    talk = _Tracked()
    talk.created("r1")
    waiting = asyncio.create_task(talk.tracker.wait_all_ended())
    await asyncio.sleep(RESPONSE_DEADLINE_SECONDS - 5)
    talk.created("r2")

    await asyncio.sleep(RESPONSE_DEADLINE_SECONDS - 5)
    assert not waiting.done()
    await talk.tracker.done("r2", in_band=True)
    await settle()

    assert waiting.result() is False


# --- a tool's output waits for its own response ------------------------------------------------


@in_instant_time
async def test_a_tool_output_waits_for_its_own_reply_only() -> None:
    talk = _Tracked()
    talk.created("r1")
    talk.created("r2")  # r1's done was lost

    assert not await talk.tracker.wait_own_done("r1")  # at once: r2 does not hold it
    assert not await talk.tracker.wait_own_done("r2")  # to r2's deadline
    assert not talk.tracker.is_idle  # the wait ends no response

    talk.created("r3")
    await talk.tracker.done("r3", in_band=True)
    assert await talk.tracker.wait_own_done("r3")


@in_instant_time
async def test_a_tool_output_whose_reply_ends_while_it_waits_goes() -> None:
    talk = _Tracked()
    talk.created("r1")
    waiting = asyncio.create_task(talk.tracker.wait_own_done("r1"))
    await settle()
    assert not waiting.done()

    await talk.tracker.done("r1", in_band=True)

    assert await waiting


@in_instant_time
async def test_a_session_end_releases_a_tool_output_waiting_on_its_reply() -> None:
    talk = _Tracked()
    talk.created("r1")
    waiting = asyncio.create_task(talk.tracker.wait_own_done("r1"))
    await settle()

    talk.tracker.clear()

    assert not await waiting
    assert talk.tracker.is_idle


@in_instant_time
async def test_wait_for_response_done_returns_true_when_set() -> None:
    """A call that names no response waits for them all."""
    assert await _Tracked().tracker.wait_own_done(None)


@in_instant_time
async def test_wait_for_response_done_times_out() -> None:
    talk = _Tracked()
    talk.created("r1")

    assert not await talk.tracker.wait_own_done(None)


# --- the answer to a create --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "refused"),
    [("created", False), ("refused", True), ("another error", False), ("nothing", False)],
)
@in_instant_time
async def test_a_create_is_answered_by_its_start_or_an_error(answer: str, refused: bool) -> None:
    talk = _Tracked()
    talk.tracker.create_refused()  # the last create's answer, which the next one forgets
    talk.tracker.expect_answer()
    waiting = asyncio.create_task(talk.tracker.wait_answer())
    await settle()
    assert not waiting.done()

    if answer == "created":
        talk.created("r1")
    elif answer == "refused":
        talk.tracker.create_refused()
    elif answer == "another error":
        talk.tracker.error_came()

    assert await waiting is refused


# --- which item a response answers -------------------------------------------------------------


@pytest.mark.parametrize("reason", ["is_follow_up", "is_nudge", "is_first_since_transcript", None])
@pytest.mark.parametrize("in_band", [True, False])
def test_a_response_answers_the_heard_item_for_three_reasons(
    reason: str | None, in_band: bool
) -> None:
    talk = _Tracked()
    talk.created("r1", "i1", in_band=in_band)
    reasons = {"is_follow_up": False, "is_nudge": False, "is_first_since_transcript": False}
    if reason is not None:
        reasons[reason] = True

    talk.tracker.mark_answer("r1", **reasons)

    answers = in_band and reason is not None
    assert talk.tracker.answered_item("r1") == ("i1" if answers else None)
    assert talk.tracker.answered_item("another") is None


def test_a_response_before_anyone_spoke_answers_nobody() -> None:
    talk = _Tracked()
    talk.tracker.created("greeting", heard_item=None, in_band=True)

    talk.tracker.mark_answer(
        "greeting", is_follow_up=True, is_nudge=False, is_first_since_transcript=False
    )

    assert talk.tracker.answered_item("greeting") is None


# --- an interrupt ------------------------------------------------------------------------------


def test_an_interrupted_replys_sound_is_dropped_until_the_next_response(caplog: Any) -> None:
    caplog.set_level(logging.INFO)
    talk = _Tracked()
    talk.created("r1")
    assert not talk.tracker.drops_sound()

    talk.tracker.interrupt()
    talk.tracker.drop_rest()
    assert [talk.tracker.drops_sound() for _ in range(3)] == [True, True, True]
    talk.tracker.log_dropped_sound()
    assert "interrupt: cancelling response r1" in caplog.messages
    assert "interrupt: dropped 3 audio deltas of the cancelled response" in caplog.messages

    talk.created("r2")
    assert not talk.tracker.drops_sound()
    assert talk.tracker.was_interrupted("r1")
    assert not talk.tracker.was_interrupted("r2")


def test_nothing_was_interrupted_before_an_interrupt() -> None:
    """With no response yet, an interrupt marks none, and a call with no response id is not it."""
    talk = _Tracked()
    talk.tracker.interrupt()

    assert not talk.tracker.was_interrupted(None)
    assert not talk.tracker.was_interrupted("r1")
