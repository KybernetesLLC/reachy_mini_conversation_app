"""What only the app's own code can show about the writer of his instructions."""

from __future__ import annotations

import ast
from pathlib import Path

import reachy_mini_conversation_app

APP = Path(reachy_mini_conversation_app.__file__).parent


def test_nothing_else_sends_his_session_instructions() -> None:
    """The app has no caller of session.update: the companion's writer is the one."""
    senders = {
        path.name
        for path in APP.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("session.update")
    }
    assert senders == set()
