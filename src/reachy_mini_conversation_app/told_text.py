"""Speech capability: the words of the front and the tail, composed from a session's view.

What he is told comes in two layers around the talk. The front is the session's instructions: the
profile, the session block and S. The tail is one user-role item at the talk's end: the recent
text messages he answered, what is true just now, the memories that bear on the talk, a recall cue
and the moment thinker's line. The language model reuses the prompt it has processed up to the
first change, so nothing that changes from turn to turn is in the front.

Every function here is pure.

See: docs/formal/conversation-d
"""

from __future__ import annotations

from collections.abc import Sequence

from reachy_companion.base.numeric import is_number

from reachy_mini_conversation_app.told_parts import Line, View

CHARACTERS_PER_TOKEN = 3.5  # the logs' and the budget's token estimate
# The most a tail costs with every part at the end of its range:
# test_the_tail_at_the_ranges_ends_is_within_its_token_budget.
TAIL_TOKEN_BUDGET = 1360
TAIL_HEADING = "## Context for your reply (nobody said this aloud)"
RECALL_CUE = "Before you say you don't know or don't remember something, call recall."
# The backend renders the tail and the person's words after it as one user message, joined by
# a newline, so the tail closes its section before their words.
TAIL_END = "(End of context.)"
S_HEADING = "### Earlier in this talk, in short"
MESSAGES_HEADING = "### Thoughts you answered in this conversation"
NOW_HEADING = "### Just now"
MEMORIES_HEADING = "### From your memory, maybe bearing on this"
LINE_HEADING = "### This moment"


def compose_front(view: View) -> str:
    """Return his session instructions: the profile, the session block, then S.

    It reads only those three, so no part that changes from turn to turn can change it.
    """
    sections = [view.base.strip(), view.block.text.strip()]
    if view.s is not None and str(view.s.get("text") or "").strip():
        sections.append(f"{S_HEADING}\n{' '.join(str(view.s['text']).split())}")
    return "\n\n".join(section for section in sections if section)


def compose_tail(view: View, *, note: str | None = None) -> str:
    """Return the tail's text, from the messages he answered to the moment thinker's line.

    It starts with TAIL_HEADING and ends with TAIL_END, which mark it as context and not anyone's
    speech. It is never empty.

    Args:
        view: The view; its line is shown only as `shown_line` allows.
        note: A note for the one response this tail is written for, or None.
    """
    sections = [
        TAIL_HEADING,
        _section(MESSAGES_HEADING, view.messages),
        now_text(view),
        _section(MEMORIES_HEADING, view.memories),
        RECALL_CUE,
        note or "",
        line_text(view),
        TAIL_END,
    ]
    return "\n\n".join(section for section in sections if section)


def _section(heading: str, lines: Sequence[str]) -> str:
    """Return the lines under their heading, or "" with no lines."""
    return "\n".join([heading, *lines]) if lines else ""


def now_text(view: View) -> str:
    """Return the "### Just now" section, or "" when it has nothing to say.

    The time, who is here, the speaker shown, his agenda, then the lines, in the companion's
    order and words.
    """
    if view.now is None:
        return ""
    value = view.now.value
    speaker = now_speaker(view)
    lines = [
        *_text_lines([value.get("time")]),
        *_text_lines(value.get("here")),
        *([speaker] if speaker else []),
        *_text_lines(value.get("agenda")),
        *_text_lines(value.get("lines")),
    ]
    return _section(NOW_HEADING, lines)


def _text_lines(raw: object) -> list[str]:
    """Return the non-blank strings of a list, stripped; none for a value that is not a list."""
    if not isinstance(raw, list):
        return []
    return [line.strip() for line in raw if isinstance(line, str) and line.strip()]


def now_speaker(view: View) -> str | None:
    """Return the speaker line shown in this view, or None.

    The speaker's decision must not be stamped before the view's session (its memory_read_at,
    on the same monotonic clock), so a speaker decided for an earlier session is never shown.
    """
    speaker = view.now.value.get("speaker") if view.now is not None else None
    if not isinstance(speaker, dict) or view.session is None:
        return None
    text, at = speaker.get("text"), speaker.get("at")
    if not isinstance(text, str) or not text.strip():
        return None
    if not is_number(at) or at < view.session:
        return None
    return text.strip()


def line_text(view: View) -> str:
    """Return the "### This moment" section, or "" when no line is shown."""
    line = shown_line(view)
    return "" if line is None else _section(LINE_HEADING, [line.text])


def shown_line(view: View) -> Line | None:
    """Return the line shown in this view, or None.

    A line is shown only while a person's turn is open and the line is keyed by the heard item,
    so a line for an older exchange, or one that comes after its turn ended, is never shown.
    """
    line = view.line
    if line is None or view.open_item is None or line.item != view.heard:
        return None
    return line


def tail_tokens(text: str) -> int:
    """Return the token estimate of a tail's or a front's text, for the budget and the logs."""
    return round(len(text) / CHARACTERS_PER_TOKEN)
