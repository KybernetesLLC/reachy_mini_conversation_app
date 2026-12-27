"""The reply gate: what of a reply is heard, held or cut, as its transcript arrives."""

from __future__ import annotations

from typing import Any

import pytest
from gated_reply_support import (
    GatedReply,
    created,
    cut_in,
    done,
    note_played,
    sound,
    streamed_reply,
    transcript,
    wait,
    whole_reply,
    words,
)
from reachy_companion.speech.spoken_check import judge
from speech_parts_support import in_instant_time

from reachy_mini_conversation_app.reply_gate import HOLD_SECONDS, NAME_HOLD_SECONDS

PAST_THE_HOLD = HOLD_SECONDS + 0.1

JSON_RECALL = (
    "{\n"
    '  "tool_calls": [\n'
    "    {\n"
    '      "function": "recall",\n'
    '      "parameters": {\n'
    '        "query": "how Ann met Bob"\n'
    "      }\n"
    "    }\n"
    "  ]\n"
    "}"
)
JSON_RECALL_ONE_LINE = (
    '{"tool_calls": [{"function": "recall", "parameters": {"query": "how Ann met Bob"}}]}'
)


# --- a cut reply -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("(stops talking)", "stage direction"),
        ("call:stay_quiet{}", "leaked tool call"),
        ("<call:stay_quiet/>", "leaked tool call"),
        ("*sighs*", "stage direction"),
    ],
)
@pytest.mark.parametrize("sound_first", [False, True])
@in_instant_time
async def test_a_spoken_artifact_never_reaches_the_player(
    caplog: Any, text: str, kind: str, sound_first: bool
) -> None:
    reply = GatedReply()

    await reply.hear(*whole_reply(text, sound_first=sound_first))

    assert reply.played == []
    assert reply.flushes == 0  # nothing of it was released, so the reply before plays on
    cuts = [r for r in caplog.records if "spoken artifact cut" in r.getMessage()]
    assert [(r.levelname, r.getMessage()) for r in cuts] == [
        ("WARNING", f"spoken artifact cut ({kind}): {text!r}")
    ]
    assert reply.gate.cut_kind == kind


@in_instant_time
async def test_a_tag_call_split_across_deltas_is_cut() -> None:
    reply = GatedReply()

    await reply.hear(
        created(), words("<"), sound(1, 2), words("call:stay"), words("_quiet/>"), sound(3, 4)
    )

    assert reply.played == []


@in_instant_time
async def test_a_bare_one_word_call_streamed_in_pieces_is_never_heard() -> None:
    """The name alone is a word: it waits for the "{" that makes it a call."""
    reply = GatedReply()

    await reply.hear(
        created(),
        sound(1, 2),
        words("dan"),
        words("ce"),
        sound(3, 4),
        words("{x:1}"),
        transcript("dance{x:1}"),
        done(),
    )

    assert reply.played == []
    assert reply.reports == [("dance", "cut", "leaked")]


@in_instant_time
async def test_a_call_heard_before_the_gate_could_judge_it_is_reported_as_played(
    caplog: Any,
) -> None:
    """With no response being judged, sound passes: a call in it is too late to cut."""
    reply = GatedReply()

    await reply.hear(transcript("dance{x:1}"), sound(1, 2))

    assert "possible leaked tool call: dance (markup) played" in caplog.messages
    assert reply.reports == [("dance", "played", "leaked")]
    assert reply.played == [[1, 2]]


@in_instant_time
async def test_the_done_transcript_decides_when_no_delta_came() -> None:
    reply = GatedReply()

    await reply.hear(created(), sound(1, 2), transcript("(stays silent)"))

    assert reply.played == []


@in_instant_time
async def test_an_open_call_with_no_transcript_done_is_judged_whole_and_cut() -> None:
    """At the done, what words came are the whole reply."""
    reply = GatedReply()

    await reply.hear(
        created(), words('<call:idle_do_nothing{reason:<|"|>ok<|"|>}'), sound(1, 2), done()
    )

    assert reply.played == []


# --- a reply that plays ------------------------------------------------------------------------


@in_instant_time
async def test_a_single_plain_word_name_plays_whole_and_is_logged(caplog: Any) -> None:
    reply = GatedReply()

    await reply.hear(*whole_reply("Dance!", sound_first=False))

    assert reply.played == [[1, 2], [3, 4]]
    assert "possible leaked tool call: dance (plain word) played" in caplog.messages
    assert reply.runs("dance") == 0
    assert reply.reports == [("dance", "played", "leaked")]
    assert reply.gate.cut_kind is None


@in_instant_time
async def test_a_sentence_that_starts_like_a_name_plays_whole() -> None:
    reply = GatedReply()

    await reply.hear(
        created(),
        words("Stay"),
        sound(1, 2),
        words(" warm tonight."),
        sound(3, 4),
        transcript("Stay warm tonight."),
        done(),
    )

    assert reply.played == [[1, 2], [3, 4]]


@pytest.mark.parametrize("sound_first", [False, True])
@in_instant_time
async def test_a_normal_reply_plays_in_full(caplog: Any, sound_first: bool) -> None:
    """A bracket later on does not make a reply a stage direction."""
    reply = GatedReply()

    await reply.hear(*whole_reply("Sure, (I think) yes.", sound_first=sound_first))

    assert reply.played == [[1, 2], [3, 4]]
    assert "spoken artifact cut" not in caplog.text


@pytest.mark.parametrize(
    "text", ["Sure.", "Stay calm, it's fine", "I'll stay quiet while you two talk."]
)
@in_instant_time
async def test_ordinary_replies_are_released_at_once(text: str) -> None:
    reply, sizes = GatedReply(), []

    await reply.hear(created(), words(text), sound(1, 2), note_played(sizes))

    assert sizes == [1]


@in_instant_time
async def test_a_reply_that_starts_like_a_header_plays_whole() -> None:
    reply = GatedReply()

    await reply.hear(*streamed_reply("Thinking", " of pancakes", ", honestly."))

    assert len(reply.played) == 3


@in_instant_time
async def test_a_reply_with_no_transcript_done_is_logged_and_still_falls_back(caplog: Any) -> None:
    reply = GatedReply()

    await reply.hear(created(), words("Hello there."), sound(1, 2), done())

    assert reply.played == [[1, 2]]
    assert [line for line in caplog.messages if line.startswith("output gate:")] == [
        "output gate: reply judged at response.done with no transcript.done "
        "(12 chars, audio=True, gate=pass)"
    ]


@in_instant_time
async def test_a_reply_with_its_transcript_done_logs_no_fallback(caplog: Any) -> None:
    reply = GatedReply()

    await reply.hear(*whole_reply("Hello there.", sound_first=True))

    assert "output gate:" not in caplog.text


@in_instant_time
async def test_sound_with_no_words_at_all_plays_at_the_done() -> None:
    reply, sizes = GatedReply(), []

    await reply.hear(created(), sound(1, 2), note_played(sizes), done())

    assert sizes == [0]
    assert reply.played == [[1, 2]]


# --- the hold ----------------------------------------------------------------------------------


@in_instant_time
async def test_audio_before_the_transcript_is_held_then_released() -> None:
    reply, sizes = GatedReply(), []

    await reply.hear(
        created(),
        sound(1, 2),
        note_played(sizes),
        words("Sure"),
        note_played(sizes),
        sound(3, 4),
        note_played(sizes),
    )

    assert sizes == [0, 1, 2]


@in_instant_time
async def test_the_timeout_releases_audio_when_no_transcript_arrives() -> None:
    reply, sizes = GatedReply(), []

    await reply.hear(
        created(),
        sound(1, 2),
        wait(HOLD_SECONDS - 0.01),
        note_played(sizes),
        wait(0.02),
        note_played(sizes),
        sound(3, 4),
        note_played(sizes),
    )

    assert sizes == [0, 1, 2]


@in_instant_time
async def test_the_spoken_name_hold_is_bounded() -> None:
    """A reply that is so far a tool's name in words is held longer, and then plays."""
    reply, sizes = GatedReply(), []

    await reply.hear(
        created(),
        words("Stay"),
        sound(1, 2),
        wait(NAME_HOLD_SECONDS - 0.01),
        note_played(sizes),
        wait(0.02),
        note_played(sizes),
    )

    assert sizes == [0, 1]


@pytest.mark.parametrize(
    ("before", "after", "cut"),
    [
        ("", "(stops talking)", "spoken artifact cut (stage direction): '(stops talking)'"),
        (
            '{\n  "tool_calls": [{"function": "rec',
            'all", "parameters": {"query": "Tony"}}]\n}',
            "leaked tool call: recall (json) cut; executed=False",
        ),
    ],
)
@in_instant_time
async def test_an_artifact_found_after_release_flushes_the_player(
    caplog: Any, before: str, after: str, cut: str
) -> None:
    """The hold ends with nothing decided and the sound plays; then the words prove a leak."""
    reply = GatedReply()

    await reply.hear(
        created(), words(before), sound(1, 2), wait(PAST_THE_HOLD), words(after), sound(3, 4)
    )

    assert reply.flushes == 1
    assert reply.played == [[1, 2]]
    assert cut in caplog.messages


@in_instant_time
async def test_reasoning_found_after_the_hold_released_its_audio_flushes_the_player() -> None:
    """ "<" could start a tool's tag, so it waits the longer hold."""
    reply = GatedReply()

    await reply.hear(
        created(),
        words("<"),
        sound(1, 2),
        wait(NAME_HOLD_SECONDS + 0.1),
        words("thought\nThinking Process:"),
        sound(3, 4),
    )

    assert reply.flushes == 1
    assert reply.played == [[1, 2]]


@pytest.mark.parametrize("said_next", ["Sure", "Sure, here it is."])
@in_instant_time
async def test_a_barge_in_drops_held_audio(said_next: str) -> None:
    """The held sound is gone for good, at a person's words and at the companion's interrupt."""
    reply = GatedReply()

    await reply.hear(
        created(), sound(1, 2), cut_in(), words(said_next), wait(PAST_THE_HOLD), done()
    )

    assert reply.played == []


@in_instant_time
async def test_a_closed_session_drops_held_audio_and_lets_the_next_sound_pass() -> None:
    reply = GatedReply()

    await reply.hear(created(), sound(1, 2))
    reply.gate.session_closed()
    await reply.hear(wait(PAST_THE_HOLD), sound(3, 4))

    assert reply.played == [[3, 4]]


# --- a tool's name in words, and its bare tag --------------------------------------------------


@in_instant_time
async def test_a_spoken_name_split_across_deltas_waits_for_the_whole_reply() -> None:
    reply = GatedReply()

    await reply.hear(
        created(),
        words("Stay"),
        sound(1, 2),
        words(" quiet."),
        sound(3, 4),
        transcript("Stay quiet."),
        done(),
    )

    assert reply.played == []
    assert reply.runs("stay_quiet") == 1


@pytest.mark.parametrize(
    "text",
    [
        "Stay quiet.",
        "<stay_quiet/>",
        "<call:stay_quiet/>",
        "<call:stay_quiet></call>",
        '<call:stay_quiet{reason:<|"|>side talk<|"|>}/>',
        '<call:stay_quiet{reason:<|"|>' + "side talk " * 22 + '<|"|>}/>',
    ],
)
@in_instant_time
async def test_a_leak_whose_verdict_comes_after_the_short_hold_is_never_voiced(text: str) -> None:
    """Words may follow it, so only the whole transcript decides, and that comes after its sound."""
    reply = GatedReply()

    await reply.hear(
        created(), words(text), sound(1, 2), wait(PAST_THE_HOLD), sound(3, 4), transcript(text)
    )

    assert reply.played == []
    assert reply.flushes == 0
    assert reply.runs("stay_quiet") == 1


@pytest.mark.parametrize("sound_first", [False, True])
@in_instant_time
async def test_a_bare_tag_is_cut_with_no_audio_released(caplog: Any, sound_first: bool) -> None:
    reply = GatedReply()

    await reply.hear(*whole_reply("<stay_quiet/>", sound_first=sound_first))

    assert (reply.played, reply.flushes) == ([], 0)
    assert "leaked tool call: stay_quiet (markup) cut; executed=True" in caplog.messages
    assert reply.runs("stay_quiet") == 1


@in_instant_time
async def test_a_bare_tag_split_across_deltas_is_held_then_cut() -> None:
    reply = GatedReply()

    await reply.hear(
        created(),
        words("<sta"),
        sound(1, 2),
        words("y_quiet/>"),
        sound(3, 4),
        transcript("<stay_quiet/>"),
    )

    assert (reply.played, reply.flushes) == ([], 0)
    assert reply.runs("stay_quiet") == 1


@pytest.mark.parametrize("tag", ["<stay_quiet/>", "<call:stay_quiet/>"])
@in_instant_time
async def test_a_bare_tag_then_words_in_the_next_delta_is_spoken_whole(tag: str) -> None:
    reply = GatedReply()

    await reply.hear(
        created(),
        words(tag),
        sound(1, 2),
        words(" Sure, it leaves at three."),
        sound(3, 4),
        transcript(f"{tag} Sure, it leaves at three."),
    )

    assert reply.played == [[1, 2], [3, 4]]
    assert reply.runs("stay_quiet") == 0
    assert reply.gate.cut_kind is None


@pytest.mark.parametrize("text", ["<stay quiet/>", "<speak><stay_quiet/></speak>"])
@in_instant_time
async def test_a_spaced_or_ssml_wrapped_tool_tag_is_cut_with_no_audio(text: str) -> None:
    reply = GatedReply()

    await reply.hear(*whole_reply(text, sound_first=False))

    assert (reply.played, reply.flushes) == ([], 0)
    assert reply.runs("stay_quiet") == 1


# --- calls written as JSON ---------------------------------------------------------------------


@pytest.mark.parametrize("text", [JSON_RECALL, JSON_RECALL_ONE_LINE])
@pytest.mark.parametrize("sound_first", [False, True])
@in_instant_time
async def test_a_json_tool_calls_leak_is_cut_from_speech(
    caplog: Any, text: str, sound_first: bool
) -> None:
    reply = GatedReply()

    await reply.hear(*whole_reply(text, sound_first=sound_first))

    assert reply.played == []
    assert "leaked tool call: recall (json) cut; executed=False" in caplog.messages
    assert reply.runs("recall") == 0
    assert reply.reports == [("recall", "cut", "leaked")]


@pytest.mark.parametrize(
    "pieces",
    [
        # inside a key and inside a string
        (
            '{"tool_ca',
            'lls": [{"func',
            'tion": "rec',
            'all", "parameters": {"query": "how An',
            'n met Bob"}}]}',
        ),
        # the pretty-printed form, split at and across its newlines
        (*(line + "\n" for line in JSON_RECALL.split("\n")[:-1]), "}"),
        (
            "{",
            "\n  ",
            '"tool_calls": [\n    {\n      "fun',
            'ction": "recall",\n      "param',
            JSON_RECALL[JSON_RECALL.index('eters"') :],
        ),
    ],
)
@in_instant_time
async def test_a_json_tool_call_split_across_deltas_is_cut(pieces: tuple[str, ...]) -> None:
    assert "".join(pieces) in (JSON_RECALL, JSON_RECALL_ONE_LINE)
    reply = GatedReply()

    await reply.hear(*streamed_reply(*pieces))

    assert reply.played == []
    assert reply.runs("recall") == 0
    assert reply.reports == [("recall", "cut", "leaked")]


@in_instant_time
async def test_a_bare_json_function_object_is_cut(caplog: Any) -> None:
    reply = GatedReply()

    await reply.hear(
        *whole_reply('{"name": "dance", "arguments": {"move": "wiggle"}}', sound_first=True)
    )

    assert reply.played == []
    assert "leaked tool call: dance (json) cut; executed=False" in caplog.messages
    assert reply.reports == [("dance", "cut", "leaked")]


@in_instant_time
async def test_a_leaked_json_call_to_a_leak_safe_tool_runs_like_markup(caplog: Any) -> None:
    reply = GatedReply()

    await reply.hear(
        *whole_reply(
            '{"tool_calls": [{"function": "stay_quiet", "parameters": {"reason": "not me"}}]}',
            sound_first=True,
        )
    )

    assert reply.played == []
    assert "leaked tool call: stay_quiet (json) cut; executed=True" in caplog.messages
    assert reply.runs("stay_quiet") == 1
    assert reply.reports == [("stay_quiet", "ok", "leaked")]


@in_instant_time
async def test_each_json_call_in_a_list_goes_through_the_leaked_call_path() -> None:
    reply = GatedReply()

    await reply.hear(
        *whole_reply(
            '{"tool_calls": [{"function": "stay_quiet", "parameters": {}}, '
            '{"function": "teleport", "parameters": {}}, {"name": "dance", "arguments": "{}"}]}',
            sound_first=True,
        )
    )

    assert reply.played == []
    assert (reply.runs("stay_quiet"), reply.runs("dance")) == (1, 0)
    assert sorted(reply.reports) == [("dance", "cut", "leaked"), ("stay_quiet", "ok", "leaked")]


@in_instant_time
async def test_an_unknown_json_tool_is_cut_but_not_run(caplog: Any) -> None:
    """No tool has the name, so there is no tool to report."""
    reply = GatedReply()

    await reply.hear(
        *whole_reply(
            '{"tool_calls": [{"function": "teleport", "parameters": {"to": "Paris"}}]}',
            sound_first=True,
        )
    )

    assert reply.played == []
    assert not any(reply.runs(name) for name in reply.tools)
    assert reply.reports == []
    assert "spoken artifact cut (leaked tool call)" in caplog.text


@pytest.mark.parametrize(
    "pieces",
    [
        ("the set {a, b}", " has two members."),
        ("{a, b}", " is a set."),
        ("{", "a, b} is a set."),
        ('{"quoted"', " is how you write it."),
    ],
)
@in_instant_time
async def test_speech_with_braces_that_is_not_a_tool_call_is_spoken(
    pieces: tuple[str, ...],
) -> None:
    reply = GatedReply()

    await reply.hear(*streamed_reply(*pieces))

    assert len(reply.played) == len(pieces)
    assert reply.reports == []
    # Released as soon as it cannot be a call, not at the end of the reply:
    first = "".join(pieces)[: len(pieces[0]) + (2 if pieces[0] == "{" else 0)]
    assert judge(first, reply.gate.names).action == "play"


@in_instant_time
async def test_markup_leaks_still_behave_as_before(caplog: Any) -> None:
    """Markup with braces in it is markup: the JSON rule does not take it."""
    reply = GatedReply()

    await reply.hear(*whole_reply('<call:recall{query:<|"|>Tony<|"|>}/>', sound_first=True))

    assert reply.played == []
    assert "leaked tool call: recall (markup) cut; executed=False" in caplog.messages
    assert reply.reports == [("recall", "cut", "leaked")]


# --- reasoning written out ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "pieces",
    [
        ("<thou", "ght\nThink", "ing Pro", "cess:\n1. Current state: ", "asked about soup."),
        ("Thin", "king", " Process", ":", "\n1. Current state: asked about soup."),
        ("**Th", "ought Pro", "cess**", "\nThey asked about soup."),
    ],
)
@in_instant_time
async def test_plain_reasoning_split_across_deltas_is_cut_and_marked(
    pieces: tuple[str, ...],
) -> None:
    reply = GatedReply()

    await reply.hear(*streamed_reply(*pieces))

    assert reply.played == []
    assert reply.gate.cut_kind == "thinking"


# --- what leaves the talk ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("steps", "is_marked"),
    [
        (whole_reply("<call:recall{}/>", sound_first=False), True),
        (whole_reply("Hello there.", sound_first=False), False),
        # Words after the release are read too, though no whole transcript came.
        ((created(), words("Sure, here. "), words("<tool_code> express() </tool_code>")), True),
        # A cut-in inside a tag leaves it open.
        ((created(), words("Sure. "), words("<tool_code> express(")), True),
        ((created(), words("I like music (jazz")), False),
    ],
)
@in_instant_time
async def test_a_reply_that_carries_a_call_is_marked_to_leave_the_talk(
    steps: tuple[Any, ...], is_marked: bool
) -> None:
    reply = GatedReply()

    await reply.hear(*steps)

    assert reply.gate.is_marked is is_marked
