"""What is done about a leaked call: its report, its run, the scrub, and the tags' note."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from gated_reply_support import GatedReply, created, sound, transcript, whole_reply
from speech_parts_support import FakeConnection, FakeTool, in_instant_time, registry_of, settle

from reachy_mini_conversation_app.leaked_markup import TAGS_NOTE, leakable_names

INTERACT_REPLY = (
    '<p> <interact> <call name="express" args="{feeling: \'curiosity\', intensity: 0.4}"/>'
)


def _done(*message_ids: str) -> Any:
    """Return a done event whose response made these messages, and one tool call."""
    output = [SimpleNamespace(type="message", id=item_id) for item_id in message_ids]
    output.append(SimpleNamespace(type="function_call", id="call1"))
    return SimpleNamespace(response=SimpleNamespace(output=output))


# --- the names a reply may leak ----------------------------------------------------------------


def test_a_retired_leak_safe_name_stays_known_to_the_gate() -> None:
    registry = registry_of(FakeTool("stay_quiet", leak_safe=True))()

    names = leakable_names(["stay_quiet"], registry)

    for name in ("idle_do_nothing", "stay_quiet"):
        tool = names.find(name)
        assert tool is not None
        assert tool.leak_safe


def test_a_loaded_tool_keeps_its_own_entry_over_a_retired_one() -> None:
    registry = registry_of(FakeTool("idle_do_nothing"))()

    tool = leakable_names(["idle_do_nothing"], registry).find("idle_do_nothing")

    assert tool is not None
    assert not tool.leak_safe


# --- a leaked call -----------------------------------------------------------------------------


@pytest.mark.parametrize("sound_first", [False, True])
@in_instant_time
async def test_a_bare_leak_safe_name_is_cut_run_reported_and_marked(
    caplog: Any, sound_first: bool
) -> None:
    reply = GatedReply()

    await reply.hear(*whole_reply("stay_quiet", sound_first=sound_first))

    assert reply.played == []
    assert "leaked tool call: stay_quiet (underscore name) cut; executed=True" in caplog.messages
    assert reply.runs("stay_quiet") == 1
    assert reply.reports == [("stay_quiet", "ok", "leaked")]
    assert reply.gate.cut_kind == "leaked tool call"


@in_instant_time
async def test_a_leaked_tool_that_is_not_leak_safe_is_cut_and_never_run(caplog: Any) -> None:
    reply = GatedReply()

    await reply.hear(*whole_reply("Web search.", sound_first=True))

    assert reply.played == []
    assert "leaked tool call: web_search (spoken name) cut; executed=False" in caplog.messages
    assert reply.runs("web_search") == 0
    assert reply.reports == [("web_search", "cut", "leaked")]


@in_instant_time
async def test_a_leaked_retired_name_is_cut_and_never_run_or_reported() -> None:
    reply = GatedReply()

    await reply.hear(*whole_reply("idle_do_nothing", sound_first=True))

    assert reply.gate.cut_kind == "leaked tool call"
    assert reply.reports == []


@in_instant_time
async def test_a_leaked_tool_that_fails_is_reported_and_ends_nothing(caplog: Any) -> None:
    reply = GatedReply()
    reply.tools["stay_quiet"].failure = ValueError("no")

    await reply.hear(*whole_reply("stay_quiet", sound_first=True))

    assert reply.reports == [("stay_quiet", "error", "leaked")]
    assert "leaked tool call: stay_quiet failed: ValueError: no" in caplog.messages


# --- a leaked express --------------------------------------------------------------------------


@in_instant_time
async def test_a_leaked_express_runs_with_its_feeling() -> None:
    reply = GatedReply()

    reply.leaks.act_on(
        '<tool_code> express(feeling="happy", intensity=0.6) </tool_code> Fun!', is_marked=True
    )
    await settle()

    assert reply.tools["express"].runs == [{"feeling": "happy", "intensity": 0.6}]
    assert reply.reports == [("express", "ok", "leaked")]


@in_instant_time
async def test_the_2113_interact_reply_runs_express_and_is_deleted(caplog: Any) -> None:
    """A call in a wrapper of no known name is still a call to `express`."""
    reply = GatedReply()

    await reply.hear(*whole_reply(INTERACT_REPLY, sound_first=True))
    reply.leaks.act_on(INTERACT_REPLY, is_marked=reply.gate.is_marked)
    await reply.leaks.scrub(_done("it10"))
    await settle()

    assert reply.tools["express"].runs == [{"feeling": "curiosity", "intensity": 0.4}]
    assert reply.connection is not None
    assert reply.connection.sent == [("delete", "it10")]
    assert "does not know" not in caplog.text


@pytest.mark.parametrize("tail", ["", " That was fun!"])
@in_instant_time
async def test_the_2113_shape_streamed_is_cut_before_any_audio_and_runs_express_once(
    tail: str,
) -> None:
    """One character at a time, alone and followed by words, with sound held from the start."""
    reply = GatedReply()
    said = INTERACT_REPLY + tail

    await reply.hear(created(), sound(1, 2))
    for character in said:
        reply.gate.add_words(character)
        assert reply.played == []
    await reply.hear(transcript(said), sound(3, 4))
    reply.leaks.act_on(said, is_marked=reply.gate.is_marked)
    await settle()

    assert reply.played == []
    assert reply.gate.cut_kind == "leaked tool call"
    assert reply.tools["express"].runs == [{"feeling": "curiosity", "intensity": 0.4}]


# --- markup of no known shape, and tags --------------------------------------------------------


def test_a_reply_with_markup_the_gate_passed_raises_the_alarm(caplog: Any) -> None:
    reply = GatedReply()

    reply.leaks.act_on("<new_wrapper> something(1) </new_wrapper> Hello.", is_marked=False)
    reply.leaks.act_on("Hello there.", is_marked=False)

    assert "reply markup the gate does not know: new_wrapper" in caplog.messages
    assert reply.reports == [("new_wrapper", "unrecognised shape", "leaked")]


def test_a_tagged_reply_is_counted_and_the_model_told_once_a_session(caplog: Any) -> None:
    reply = GatedReply()

    assert reply.leaks.without_tags("<speak>I'd love to!</speak>") == "I'd love to!"
    assert reply.leaks.without_tags("<speak>Oh, you're right!</speak>") == "Oh, you're right!"
    assert reply.leaks.without_tags("Plain words.") == "Plain words."
    assert reply.notes == [TAGS_NOTE]
    assert "2 tagged reply(s) so far" in caplog.messages[-1]

    reply.connection = FakeConnection()  # a new session
    reply.leaks.without_tags("<speak>Hi</speak>")
    assert reply.notes == [TAGS_NOTE, TAGS_NOTE]


# --- the scrub ---------------------------------------------------------------------------------


@in_instant_time
async def test_a_reply_with_markup_is_deleted_at_its_end_and_nothing_put_back() -> None:
    reply = GatedReply()
    reply.prune.seen(SimpleNamespace(id="it1", type="message", role="assistant"))

    await reply.leaks.scrub(_done("it1"))

    assert reply.connection is not None
    assert reply.connection.sent == [("delete", "it1")]
    assert "it1" not in reply.prune.items  # the prune never deletes it again


@in_instant_time
async def test_a_failed_delete_leaves_the_rest_to_go(caplog: Any) -> None:
    reply = GatedReply()
    assert reply.connection is not None
    reply.connection.failures["delete"] = RuntimeError("closed")

    await reply.leaks.scrub(_done("it2", "it3"))

    assert [r.levelname for r in caplog.records] == ["ERROR", "ERROR"]
    assert caplog.messages == [f"leaked reply {item}: not scrubbed" for item in ("it2", "it3")]


@in_instant_time
async def test_the_session_end_scrubs_nothing() -> None:
    reply = GatedReply()
    reply.connection = None

    await reply.leaks.scrub(_done("it5"))

    assert reply.reports == []
    assert reply.played == []
