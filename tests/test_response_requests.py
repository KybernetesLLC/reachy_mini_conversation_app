"""The kinds of request for a response, told apart by their tags."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from reachy_companion.speech.speech_ports import ResponseRequest

from reachy_mini_conversation_app.response_requests import (
    ANNOUNCEMENT,
    FILLER_TAG,
    NUDGE_TAG,
    THOUGHT_TAG,
    is_in_band,
    is_nudge,
    is_out_of_band,
    nudge_request,
    out_of_band_request,
    response_id,
    response_tag,
    tagged,
    thought_id,
)

FILLER = out_of_band_request(tagged(FILLER_TAG), ["audio"], "Say: hm.", [])
THOUGHT = out_of_band_request({**tagged(THOUGHT_TAG), THOUGHT_TAG: "t1"}, ["text"], None, [])


@pytest.mark.parametrize(
    ("request_made", "outside", "nudge", "thought"),
    [
        ({}, False, False, None),
        ({ANNOUNCEMENT: "Tea is ready."}, False, False, None),
        (nudge_request(), False, True, None),
        (FILLER, True, False, None),
        (THOUGHT, True, False, "t1"),
    ],
)
def test_each_kind_of_request_is_told_from_the_others(
    request_made: ResponseRequest, outside: bool, nudge: bool, thought: str | None
) -> None:
    assert is_out_of_band(request_made) is outside
    assert is_nudge(request_made) is nudge
    assert thought_id(request_made) == thought


def test_a_request_with_no_instructions_leaves_the_sessions_in_force() -> None:
    body: Any = THOUGHT["response"]
    assert "instructions" not in body
    filler: Any = FILLER["response"]
    assert filler["instructions"] == "Say: hm."


@pytest.mark.parametrize(
    ("tag", "in_band"),
    [(None, True), (NUDGE_TAG, True), (THOUGHT_TAG, False), (FILLER_TAG, False), ("other", False)],
)
def test_in_band_follows_the_band_tag(tag: str | None, in_band: bool) -> None:
    metadata = None if tag is None else tagged(tag)
    event = SimpleNamespace(response=SimpleNamespace(id="r1", metadata=metadata))

    assert is_in_band(event) is in_band
    assert (response_tag(event), response_id(event)) == (tag, "r1")


def test_an_event_with_no_response_is_his_own_with_no_id() -> None:
    assert is_in_band(SimpleNamespace())
    assert response_id(SimpleNamespace()) is None
