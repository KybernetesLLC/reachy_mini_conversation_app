"""The turn's times: which response is the first to answer, and the latency lines."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest
from speech_parts_support import in_instant_time

from reachy_mini_conversation_app.turn_marks import TurnMarks


@pytest.fixture(autouse=True)
def _log_the_times(caplog: Any) -> None:
    caplog.set_level(logging.INFO)


@in_instant_time
async def test_only_the_first_response_after_a_transcript_answers_it(caplog: Any) -> None:
    marks = TurnMarks()
    assert not marks.awaits_response
    assert not marks.response_created()

    marks.transcript_came()
    assert marks.awaits_response
    await asyncio.sleep(0.25)
    assert marks.response_created()

    assert not marks.awaits_response
    assert not marks.response_created()
    assert caplog.messages == ["Turn latency: response.created 250 ms after user transcript"]


@in_instant_time
async def test_the_first_sound_is_logged_once_a_turn(caplog: Any) -> None:
    marks = TurnMarks()
    marks.sound_came()  # before any turn: a greeting
    assert not marks.has_sounded

    marks.transcript_came()
    await asyncio.sleep(0.5)
    marks.sound_came()
    marks.sound_came()

    assert marks.has_sounded
    assert caplog.messages == ["Turn latency: first audio delta 500 ms after user transcript"]
    marks.speech_started()
    assert not marks.has_sounded


@in_instant_time
async def test_a_search_result_makes_the_next_sound_the_answers(caplog: Any) -> None:
    marks = TurnMarks()
    marks.transcript_came()
    marks.sound_came()  # the filler
    caplog.clear()

    marks.search_result_came()
    await asyncio.sleep(2.0)
    marks.sound_came()
    marks.sound_came()

    assert caplog.messages == ["search answer: first audio 2000 ms after the user's transcript"]


def test_a_new_session_forgets_the_open_turn_and_keeps_its_first_sound() -> None:
    marks = TurnMarks()
    marks.transcript_came()
    marks.sound_came()

    marks.session_opened()

    assert not marks.awaits_response
    assert marks.has_sounded
