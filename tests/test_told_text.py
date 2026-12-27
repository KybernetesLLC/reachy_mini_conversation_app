"""The words of the front and the tail.

The properties run over the real ranges of the parts he is told.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from reachy_mini_conversation_app.told_parts import Line, Now
from reachy_mini_conversation_app.told_text import (
    LINE_HEADING,
    MEMORIES_HEADING,
    MESSAGES_HEADING,
    NOW_HEADING,
    RECALL_CUE,
    S_HEADING,
    TAIL_END,
    TAIL_HEADING,
    TAIL_TOKEN_BUDGET,
    compose_front,
    compose_tail,
    tail_tokens,
)
from told_support import ACT, HI, MEMORY, NOTE, SESSION, now_part, view_with


def test_the_front_is_the_profile_then_the_block_then_s() -> None:
    """The front is the profile, the session block, then S, in that order."""
    assert (
        compose_front(view_with())
        == f"BASE\n\n## Your memory\nturns\n\n{S_HEADING}\nAlli asked about ferries."
    )


def test_the_tail_is_the_heading_messages_just_now_the_cue_a_note_then_the_line() -> None:
    """The tail's sections come in a fixed order between its heading and its end line."""
    value = now_part(
        1,
        speaker={"text": "Ada is speaking to you.", "at": SESSION},
        here=["Ada is here."],
        agenda=["A timer, due today 16:05."],
        lines=["You're bright."],
    ).value
    view = view_with(
        messages=(HI,),
        now=Now(value, 1, None),
        line=Line("i1", 1, ACT, 1, None, 0.0),
        memories=(MEMORY,),
        open_item="i2",
        heard="i1",
    )
    assert compose_tail(view, note="NOTE").split("\n\n") == [
        TAIL_HEADING,
        f"{MESSAGES_HEADING}\n{HI}",
        f"{NOW_HEADING}\nIt's noon.\nAda is here.\nAda is speaking to you.\n"
        "A timer, due today 16:05.\nYou're bright.",
        f"{MEMORIES_HEADING}\n{MEMORY}",
        RECALL_CUE,
        "NOTE",
        f"{LINE_HEADING}\n{ACT}",
        TAIL_END,
    ]


def test_a_tail_with_no_parts_is_never_empty() -> None:
    """With no per-turn parts the tail is its heading, the recall cue and its end line."""
    assert compose_tail(view_with()) == f"{TAIL_HEADING}\n\n{RECALL_CUE}\n\n{TAIL_END}"


def test_an_older_sessions_speaker_is_never_shown() -> None:
    """A speaker line stamped before the session's start is left out of the tail."""
    old = Now(
        now_part(1, speaker={"text": "Ada is speaking to you.", "at": SESSION - 0.5}).value, 1, None
    )
    assert "Ada" not in compose_tail(view_with(now=old))
    fresh = Now(
        now_part(2, speaker={"text": "Ada is speaking to you.", "at": SESSION}).value, 2, None
    )
    assert "Ada is speaking to you." in compose_tail(view_with(now=fresh))


def test_a_line_shows_only_while_a_turn_is_open_and_keyed_by_the_heard_item() -> None:
    """The moment's line shows only in an open turn that follows the item it was written for."""
    line = Line("i1", 1, ACT, 1, None, 0.0)
    its_turn = view_with(line=line, open_item="i2", heard="i1")
    its_turn_ended = view_with(line=line, open_item=None, heard="i1")
    a_later_exchange = view_with(line=line, open_item="i3", heard="i2")
    assert ACT in compose_tail(its_turn)
    assert ACT not in compose_tail(its_turn_ended)
    assert ACT not in compose_tail(a_later_exchange)


# The ends of the parts' real ranges. "Just now" is cut by awareness settings' now_chars, the
# agenda left out; the agenda by reminder_words' AGENDA_ROWS and a count line; the messages by
# answered_messages' MAX and LINE_MAX; the moment's line by moment_thinker's LINE_MAX; and the
# memories by memories_part's settings.
NOW_CHARS = 1000
MEMORY_LINES = 5
MEMORY_CHARS = 875
AGENDA_LINES = 6
AGENDA_LINE_CHARS = 80
MESSAGES = 5
MESSAGE_CHARS = 300
LINE_CHARS = 140

_words = st.text(
    alphabet=st.characters(min_codepoint=33, max_codepoint=126), min_size=1, max_size=40
)


def _sentence(max_chars: int) -> st.SearchStrategy[str]:
    return (
        st.lists(_words, min_size=1, max_size=40)
        .map(" ".join)
        .map(lambda text: text[:max_chars].strip())
        .filter(bool)
    )


@st.composite
def _per_turn_parts(draw) -> dict:
    """Draw "just now", the messages, a line and the turn's keys, each within its real range."""
    now_lines, budget = [], NOW_CHARS
    for _ in range(draw(st.integers(0, 12))):
        if budget < 2:
            break
        text = draw(_sentence(min(budget - 1, 200)))
        now_lines.append(text)
        budget -= len(text) + 1
    time_line, here, lines = (now_lines[:1] or [None])[0], now_lines[1:4], now_lines[4:]
    speaker_at = draw(st.sampled_from([SESSION - 1.0, SESSION, SESSION + 1.0]))
    speaker = draw(st.none() | _sentence(100).map(lambda text: {"text": text, "at": speaker_at}))
    agenda = draw(st.lists(_sentence(AGENDA_LINE_CHARS), max_size=AGENDA_LINES))
    value = {"time": time_line, "here": here, "speaker": speaker, "lines": lines, "agenda": agenda}
    memories, memory_budget = [], MEMORY_CHARS
    for _ in range(draw(st.integers(0, MEMORY_LINES))):
        if memory_budget < 2:
            break
        text = draw(_sentence(memory_budget - 1))
        memories.append(text)
        memory_budget -= len(text) + 1
    has_now = draw(st.booleans())
    line_item = draw(st.sampled_from(["i1", "i9"]))
    return {
        "now": Now(value, 1, None) if has_now else None,
        "messages": tuple(draw(st.lists(_sentence(MESSAGE_CHARS), max_size=MESSAGES))),
        "line": draw(
            st.none()
            | _sentence(LINE_CHARS).map(lambda text: Line(line_item, 1, text, 1, None, 0.0))
        ),
        "memories": tuple(memories),
        "open_item": draw(st.none() | st.just("i2")),
        "heard": "i1",
    }


@settings(max_examples=100, deadline=None)
@given(parts=_per_turn_parts(), other=_per_turn_parts())
def test_property_the_front_is_byte_identical_for_any_per_turn_parts(
    parts: dict, other: dict
) -> None:
    """FrontStable: no per-turn part changes the front's bytes."""
    assert (
        compose_front(view_with(**parts))
        == compose_front(view_with(**other))
        == compose_front(view_with())
    )


@settings(max_examples=100, deadline=None)
@given(parts=_per_turn_parts(), note=st.none() | st.just(NOTE))
def test_property_every_per_turn_part_given_appears_in_the_tail(
    parts: dict, note: str | None
) -> None:
    """Every per-turn part given appears in the tail, and a part not given leaves no section."""
    view = view_with(**parts)
    tail = compose_tail(view, note=note)
    assert tail.startswith(TAIL_HEADING) and tail.endswith(TAIL_END) and RECALL_CUE in tail
    assert all(message in tail for message in view.messages)
    assert all(memory in tail for memory in view.memories)
    if not view.memories:
        assert MEMORIES_HEADING not in tail
    if view.now is not None:
        value = view.now.value
        given_lines = [value["time"] or "", *value["here"], *value["agenda"], *value["lines"]]
        assert all(line in tail for line in given_lines)
        speaker = value["speaker"]
        if speaker is not None and speaker["at"] >= SESSION:
            assert speaker["text"] in tail
    if view.line is not None and view.open_item is not None and view.line.item == view.heard:
        assert tail.endswith(f"{LINE_HEADING}\n{view.line.text}\n\n{TAIL_END}")
    else:
        assert LINE_HEADING not in tail
    if not view.messages:
        assert MESSAGES_HEADING not in tail
    if view.now is None:
        assert NOW_HEADING not in tail
    assert (NOTE in tail) == (note is not None)


@settings(max_examples=100, deadline=None)
@given(parts=_per_turn_parts())
def test_property_the_tail_stays_within_its_token_budget(parts: dict) -> None:
    """The tail stays within TAIL_TOKEN_BUDGET over the parts' real ranges, with a note."""
    tail = compose_tail(view_with(**parts), note=NOTE)
    assert tail_tokens(tail) <= TAIL_TOKEN_BUDGET


def test_the_tail_at_the_ranges_ends_is_within_its_token_budget() -> None:
    """The tail with every part at its range's end stays within TAIL_TOKEN_BUDGET."""
    now = {
        "time": "t" * 40,
        "here": ["h" * 80] * 3,
        "speaker": {"text": "s" * 100, "at": SESSION},
        "lines": ["l" * 99] * 6,
        "agenda": ["a" * AGENDA_LINE_CHARS] * AGENDA_LINES,
    }
    assert (
        sum(
            len(text) + 1
            for text in [now["time"], *now["here"], now["speaker"]["text"], *now["lines"]]
        )
        <= NOW_CHARS
    )
    view = view_with(
        now=Now(now, 1, None),
        messages=("m" * MESSAGE_CHARS,) * MESSAGES,
        memories=("r" * (MEMORY_CHARS // MEMORY_LINES - 1),) * MEMORY_LINES,
        line=Line("i1", 1, "x" * LINE_CHARS, 1, None, 0.0),
        open_item="i2",
        heard="i1",
    )
    assert tail_tokens(compose_tail(view, note=NOTE)) <= TAIL_TOKEN_BUDGET
