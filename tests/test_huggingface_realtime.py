"""What the app's handler keeps for itself: the reports of tool calls, and the console's parts."""

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from reachy_companion.speech.tool_calls import ToolNotification, ToolState

from reachy_mini_conversation_app.console import LocalStream
from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from speech_support import speech_ports


def _plain_handler() -> HuggingFaceRealtimeHandler:
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    return HuggingFaceRealtimeHandler(deps, speech_ports())


def _report_payload(name: str) -> dict[str, Any]:
    return {"name": name}


def test_report_tool_call_caps_queue_and_counts_drops() -> None:
    """With no observer attached, reports pile up capped at 100, dropping the oldest beyond that."""
    handler = _plain_handler()
    for i in range(105):
        handler._report_tool_call(_report_payload(f"tool{i}"))

    assert len(handler._tool_report_queue) == 100
    assert handler._tool_reports_dropped == 5
    assert handler._tool_report_queue[0]["name"] == "tool5"
    assert handler._tool_report_queue[-1]["name"] == "tool104"


def test_report_tool_call_is_plain_sync_never_awaited() -> None:
    """The reporting path is synchronous, in-memory only -- never something a tool call awaits."""
    handler = _plain_handler()
    assert not asyncio.iscoroutinefunction(handler._report_tool_call)
    assert not asyncio.iscoroutinefunction(handler._flush_tool_reports)


def test_report_tool_call_retries_backlog_in_order_without_duplicates() -> None:
    """A flaky observer leaves items queued; once it recovers, the backlog flushes once each, in order."""
    handler = _plain_handler()
    delivered: list[dict[str, Any]] = []
    attempts = {"n": 0}

    def flaky_observer(payload: dict[str, Any]) -> bool:
        attempts["n"] += 1
        if attempts["n"] <= 2:
            return False  # the supervisor (or no /rpc peer at all) is down
        delivered.append(payload)
        return True

    handler.set_tool_call_observer(flaky_observer)

    handler._report_tool_call(_report_payload("a"))
    assert delivered == []
    assert len(handler._tool_report_queue) == 1

    handler._report_tool_call(_report_payload("b"))
    assert delivered == []
    assert len(handler._tool_report_queue) == 2

    handler._report_tool_call(_report_payload("c"))
    assert delivered == [
        _report_payload("a"),
        _report_payload("b"),
        _report_payload("c"),
    ]
    assert len(handler._tool_report_queue) == 0


def test_report_tool_call_stops_draining_on_observer_exception() -> None:
    """An observer that raises leaves the item queued for a later attempt; nothing is dropped silently."""
    handler = _plain_handler()
    calls = {"n": 0}

    def raising_observer(payload: dict[str, Any]) -> bool:
        calls["n"] += 1
        raise RuntimeError("rpc broadcast failed")

    handler.set_tool_call_observer(raising_observer)
    handler._report_tool_call(_report_payload("a"))

    assert calls["n"] == 1
    assert len(handler._tool_report_queue) == 1


def test_a_result_from_a_closed_session_is_reported_as_cancelled() -> None:
    """The supervisor's counts keep the call, with no session."""
    handler = _plain_handler()
    reports: list[dict[str, Any]] = []
    handler.set_tool_call_observer(lambda report: reports.append(report) or True)
    call = ToolNotification(id="c1", tool_name="look", status=ToolState.COMPLETED, result={})
    handler._report_dropped_tool(call)
    assert [(r["name"], r["status"], r["session"]) for r in reports] == [
        ("look", "cancelled", False)
    ]


def test_the_writer_has_the_parts_the_console_holds() -> None:
    """At a session's start they are read; after that each change is passed on."""
    handler = _plain_handler()
    assert handler._service._held_parts() == {}
    part = object()
    handler.parts_source = lambda: SimpleNamespace(held={"s": part})
    assert handler._service._held_parts() == {"s": part}
    handler._service.talk.writer.parts_changed = changed = MagicMock()
    handler.parts_changed(SimpleNamespace(held={"s": part}))
    changed.assert_called_once_with({"s": part})


def test_the_console_hears_of_each_sight_and_each_reply_to_a_thought() -> None:
    """Without them no sight note is written, and a message's answer never reaches its sender."""
    handler = _plain_handler()
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    stream = LocalStream(handler, robot)
    assert handler.observers.sight == stream._dispatch_sight
    assert handler.observers.thought_reply == stream._dispatch_thought_reply
