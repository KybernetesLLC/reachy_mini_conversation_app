"""What the tests of the speech handler and the console share: the ports the app fills in."""

from collections.abc import Mapping
from typing import Any

import pytest
from reachy_companion.speech.speech_ports import SpeechPorts
from reachy_companion.speech.tool_registry import ToolRegistry

from reachy_mini_conversation_app.tools import camera as camera_tool
from reachy_mini_conversation_app.tools import core_tools


def speech_ports() -> SpeechPorts:
    """Return the ports as main.py fills them: the camera tool module and the app's registry."""
    return SpeechPorts(camera=camera_tool, tools=lambda: core_tools.get_registry())


def give_tools(monkeypatch: pytest.MonkeyPatch, tools: Mapping[str, Any]) -> None:
    """Make these the app's tools, by name, for the handler and for its parts."""
    registry = ToolRegistry([])
    registry.tools = dict(tools)
    monkeypatch.setattr(core_tools, "get_registry", lambda: registry)


def start_reply(handler: Any, response_id: str = "live") -> None:
    """Have the service begin a reply of his, as its created event would."""
    handler._tracker.created(response_id, heard_item=handler._turn_marks.heard_item, in_band=True)


def end_replies(handler: Any) -> None:
    """End every response, as when each one's done has come."""
    handler._tracker.clear()
