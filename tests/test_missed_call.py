"""The missed-call guard: a promised lookup is asked for, and a slow one is covered by a filler."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from reachy_companion.speech.speech_ports import ResponseRequest
from reachy_companion.speech.tool_calls import ToolNotification, ToolState
from speech_parts_support import FakeTool, in_instant_time, registry_of, settle

from reachy_mini_conversation_app.missed_call import FILLER_AFTER_SECONDS, MissedCallGuard
from reachy_mini_conversation_app.response_requests import nudge_request
from reachy_mini_conversation_app.turn_marks import TurnMarks

PAST_THE_WAIT = FILLER_AFTER_SECONDS + 0.1


class _Guarded:
    """A guard on a turn just heard, with what it asked for."""

    def __init__(self) -> None:
        self.asked: list[ResponseRequest] = []
        self.running: set[str] = set()
        self.is_connected = True
        self.marks = TurnMarks()
        self.guard = MissedCallGuard(
            self.marks,
            ask=self.asked.append,
            is_connected=lambda: self.is_connected,
            is_call_running=self.running.__contains__,
            tools=registry_of(
                FakeTool("web_search", kind="search"),
                FakeTool("flights", kind="lookup"),
                FakeTool("music", kind="plain"),
                FakeTool("express", kind="gesture"),
            ),
            choose_line=lambda lines: lines[0],
        )
        self.guard.turn_heard()

    def reply(self, said: str, *, calls_tool: bool = False, **ending: bool) -> bool:
        """Take one whole response; return whether it got the nudge."""
        self.guard.response_created()
        self.guard.said(said)
        if calls_tool:
            self.guard.called_tool()
        return self.guard.nudge_if_missed(
            is_filler=ending.get("is_filler", False),
            was_interrupted=ending.get("was_interrupted", False),
        )

    def lines(self) -> list[str]:
        """Return the instructions of each filler asked for."""
        return [str(request["response"]["instructions"]) for request in self.asked]  # type: ignore[index]


def _finished_call(tool: str, response: str | None, error: str | None = None) -> ToolNotification:
    """Return the report of a call that a response made."""
    return ToolNotification(
        id="c1",
        tool_name=tool,
        is_idle_tool_call=False,
        status=ToolState.FAILED if error else ToolState.COMPLETED,
        error=error,
        turn_id=response,
    )


# --- the nudge ---------------------------------------------------------------------------------


def test_a_spoken_promise_with_no_call_is_caught_once(caplog: Any) -> None:
    turn = _Guarded()

    assert turn.reply("Let me check.")
    assert "missed tool call: 'Let me check.'" in caplog.messages
    assert turn.asked == [nudge_request()]
    # The same turn: never again, never a loop.
    assert not turn.reply("Yes, I'm looking it up for you now.")
    assert len(turn.asked) == 1

    turn.guard.turn_heard()
    assert turn.reply("Let me find out.")


def test_a_promise_with_its_call_is_left_alone() -> None:
    turn = _Guarded()

    assert not turn.reply("Let me check.", calls_tool=True)
    assert turn.asked == []


def test_let_me_see_you_is_not_a_lookup() -> None:
    assert not _Guarded().reply("Sure, let me see you.")


def test_the_apps_own_filler_is_never_guarded() -> None:
    assert not _Guarded().reply("Let me check.", is_filler=True)


def test_an_interrupted_reply_is_never_guarded() -> None:
    turn = _Guarded()

    assert not turn.reply("Let me check.", was_interrupted=True)
    assert turn.guard.call_source == "turn"


def test_a_promise_with_no_session_uses_the_turns_nudge_and_asks_nothing() -> None:
    turn = _Guarded()
    turn.is_connected = False

    assert not turn.reply("Let me check.")
    assert turn.asked == []
    assert turn.guard.call_source == "missed_call_guard"


def test_a_call_after_the_nudge_names_it_as_its_source() -> None:
    turn = _Guarded()
    assert turn.guard.call_source == "turn"

    turn.reply("Let me check.")
    assert turn.guard.call_source == "missed_call_guard"

    turn.guard.turn_heard()
    assert turn.guard.call_source == "turn"


# --- the filler --------------------------------------------------------------------------------


def test_a_search_call_gets_one_filler_never_over_speech() -> None:
    turn = _Guarded()

    turn.guard.tool_started("web_search", "c1")
    assert len(turn.asked) == 1
    body: Any = turn.asked[0]["response"]
    assert body["metadata"] == {"companion": "filler"}
    assert body["conversation"] == "none"
    assert body["output_modalities"] == ["audio"]

    turn.guard.tool_started("web_search", "c2")  # once a turn
    assert len(turn.asked) == 1

    turn.guard.turn_heard()
    turn.marks.transcript_came()
    turn.marks.sound_came()
    turn.guard.tool_started("web_search", "c3")  # he already said something this turn
    assert len(turn.asked) == 1

    turn.guard.turn_heard()
    turn.marks.speech_started()
    turn.guard.tool_started("web_search", "c4")
    assert len(turn.asked) == 2
    assert turn.lines()[0] != turn.lines()[1]


@in_instant_time
async def test_a_slow_lookup_gets_a_filler_a_quick_one_and_a_song_do_not() -> None:
    turn = _Guarded()
    turn.running.update({"slow", "song"})

    turn.guard.tool_started("flights", "slow")
    await settle()
    assert turn.asked == []
    await _wait()
    assert len(turn.asked) == 1

    turn.guard.turn_heard()
    turn.guard.tool_started("flights", "quick")  # already answered when the wait ends
    turn.guard.tool_started("music", "song")  # the tool is the reply
    await _wait()
    assert len(turn.asked) == 1


def test_no_session_means_no_filler() -> None:
    turn = _Guarded()
    turn.is_connected = False

    turn.guard.tool_started("web_search", "c1")

    assert turn.asked == []


async def _wait() -> None:
    """Let the wait before a lookup's filler pass."""
    await asyncio.sleep(PAST_THE_WAIT)


# --- a tool that only gestures -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "spoke", "was_cut", "error", "only_gestured"),
    [
        ("express", True, False, None, True),
        ("express", False, False, None, False),
        ("express", True, True, None, False),  # nobody heard it
        ("express", True, False, "no motors", False),
        ("web_search", True, False, None, False),
    ],
)
def test_a_gesture_needs_no_reply_only_after_a_reply_that_was_heard(
    tool: str, spoke: bool, was_cut: bool, error: str | None, only_gestured: bool
) -> None:
    guard = _Guarded().guard
    guard.response_created()
    if spoke:
        guard.spoke()
    guard.response_done("r1", was_cut=was_cut)

    assert guard.only_gestured(_finished_call(tool, "r1", error)) is only_gestured


def test_a_newer_response_does_not_change_what_the_calling_one_was() -> None:
    guard = _Guarded().guard
    guard.response_created()
    guard.spoke()
    guard.response_done("r1", was_cut=False)
    guard.response_created()
    guard.response_done("r2", was_cut=False)

    assert guard.only_gestured(_finished_call("express", "r1"))
    assert not guard.only_gestured(_finished_call("express", "r2"))
