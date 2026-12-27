"""What only the app's own code can show about the writer of his instructions."""

from __future__ import annotations

import ast
from pathlib import Path

import reachy_mini_conversation_app
from reachy_mini_conversation_app.huggingface_realtime import MISSED_CALL_NOTE

APP = Path(reachy_mini_conversation_app.__file__).parent
# The length of the note the companion tests the tail's budget with (tests/told_support.py, NOTE).
NOTE_CHARACTERS = 156


def test_nothing_else_sends_his_session_instructions() -> None:
    """The app has no caller of session.update: the companion's writer is the one."""
    senders = {
        path.name
        for path in APP.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("session.update")
    }
    assert senders == set()


def test_the_missed_call_note_is_within_the_tails_budgeted_note() -> None:
    """The one note the handler puts in the tail is no longer than the budget's."""
    assert len(MISSED_CALL_NOTE) <= NOTE_CHARACTERS
