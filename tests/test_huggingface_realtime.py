import asyncio
import base64
import contextlib
import json
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from reachy_companion.speech import response_tracker
from reachy_companion.speech.tool_registry import ToolRegistry
from websockets.exceptions import ConnectionClosedError

import reachy_mini_conversation_app.huggingface_realtime as hf_mod
from reachy_mini_conversation_app.config import config, get_default_voice
from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler
from reachy_mini_conversation_app.instructions_writer import is_tail_item
from reachy_mini_conversation_app.streaming import AdditionalOutputs
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies
from speech_support import give_tools, speech_ports

HF_DEFAULT_VOICE = get_default_voice()


class _FakeEvent:
    """A minimal realtime event: a `type` plus arbitrary attributes."""

    def __init__(self, event_type: str, **fields: Any) -> None:
        """Store the event type and any extra attributes."""
        self.type = event_type
        self.__dict__.update(fields)


def _make_fake_realtime_client(
    *,
    events: tuple[Any, ...] = (),
    captured_update: dict[str, Any] | None = None,
    captured_connect: dict[str, Any] | None = None,
) -> Any:
    """Build a fake AsyncOpenAI-shaped client whose realtime session yields `events`.

    When given, `captured_update`/`captured_connect` record the kwargs passed to
    `session.update(...)` / `realtime.connect(...)`.
    """

    class FakeSession:
        async def update(self, **kwargs: Any) -> None:
            if captured_update is not None:
                captured_update.update(kwargs)

    class FakeNoop:
        async def append(self, **_kw: Any) -> None:
            pass

        async def create(self, **_kw: Any) -> None:
            pass

        async def cancel(self, **_kw: Any) -> None:
            pass

        async def delete(self, **_kw: Any) -> None:
            pass

    class FakeConversation:
        item = FakeNoop()

    class FakeConn:
        session = FakeSession()
        input_audio_buffer = FakeNoop()
        conversation = FakeConversation()
        response = FakeNoop()

        def __init__(self) -> None:
            self._events = iter(events)

        async def __aenter__(self) -> "FakeConn":
            return self

        async def __aexit__(self, *_args: Any) -> bool:
            return False

        async def close(self) -> None:
            pass

        def __aiter__(self) -> "FakeConn":
            return self

        async def __anext__(self) -> _FakeEvent:
            while True:
                try:
                    item = next(self._events)
                except StopIteration:
                    raise StopAsyncIteration
                if callable(item):  # a probe or pause between events: run it, yield nothing
                    result = item()
                    if asyncio.iscoroutine(result):
                        await result
                    continue
                return item

    class FakeRealtime:
        def connect(self, **kwargs: Any) -> FakeConn:
            if captured_connect is not None:
                captured_connect.update(kwargs)
            return FakeConn()

    class FakeClient:
        realtime = FakeRealtime()

    return FakeClient()


def _fake_openai_client(captured_kwargs: dict[str, Any]) -> type:
    """Return a fake AsyncOpenAI class that records its constructor kwargs."""

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)

    return FakeClient


def _fake_allocator(
    connect_url: str,
    posts: list[tuple[str, dict[str, str] | None, dict[str, str] | None]],
) -> type:
    """Return a fake httpx.AsyncClient that records allocator requests."""

    class FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, str]:
            return {"session_id": "session-123", "connect_url": connect_url}

    class FakeAsyncClient:
        def __init__(self, **_kw: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *_a: Any) -> bool:
            return False

        async def post(
            self,
            url: str,
            headers: dict[str, str] | None = None,
            json: dict[str, str] | None = None,
        ) -> FakeResponse:
            posts.append((url, headers, json))
            return FakeResponse()

    return FakeAsyncClient


def _watch_connected(handler: HuggingFaceRealtimeHandler) -> asyncio.Event:
    """Return an event set when the handler tells its session observer "started"."""
    connected = asyncio.Event()
    tell_observer = handler.observers.notify_session

    def spy(state: str, **extra: Any) -> None:
        tell_observer(state, **extra)
        if state == "started":
            connected.set()

    handler.observers.notify_session = spy  # type: ignore[method-assign]
    return connected


def _plain_handler() -> HuggingFaceRealtimeHandler:
    return HuggingFaceRealtimeHandler(
        ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()),
        speech_ports(),
    )


def _session_handler(monkeypatch: Any, events: tuple[Any, ...]) -> HuggingFaceRealtimeHandler:
    """Build a handler wired to a fake realtime client yielding `events`, ready to run a session."""
    monkeypatch.setattr(hf_mod, "get_profile_instructions", lambda: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: default)
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])
    handler = _plain_handler()
    handler.client = _make_fake_realtime_client(events=events)
    monkeypatch.setattr(type(handler.tool_manager), "start_up", MagicMock())
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())
    return handler


def _drain(handler: HuggingFaceRealtimeHandler) -> list[Any]:
    items: list[Any] = []
    while not handler.output_queue.empty():
        items.append(handler.output_queue.get_nowait())
    return items


def _messages(items: list[Any]) -> list[dict[str, Any]]:
    return [item.args[0] for item in items if isinstance(item, AdditionalOutputs)]


def _capture_tool_reports(handler: HuggingFaceRealtimeHandler) -> list[dict[str, Any]]:
    """Attach an always-delivers observer to `handler` and return the list it appends to."""
    reports: list[dict[str, Any]] = []

    def _observer(payload: dict[str, Any]) -> bool:
        reports.append(payload)
        return True

    handler.set_tool_call_observer(_observer)
    return reports


def _report_payload(name: str) -> dict[str, Any]:
    return {"name": name}


def test_handler_ignores_unsupported_hf_profile_voice(monkeypatch: Any) -> None:
    """Unsupported profile voices should not be sent to the Hugging Face backend."""
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "cedar")

    handler = HuggingFaceRealtimeHandler(
        ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()),
        speech_ports(),
    )

    assert handler.get_current_voice() == HF_DEFAULT_VOICE
    session = handler._get_session_config([])
    assert session["audio"]["output"]["voice"] == HF_DEFAULT_VOICE


def test_handler_normalizes_hf_voice_case(monkeypatch: Any) -> None:
    """Lowercase Hugging Face speaker names should resolve to the curated UI value."""
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: "serena")

    handler = HuggingFaceRealtimeHandler(
        ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()),
        speech_ports(),
    )

    assert handler.get_current_voice() == "Serena"


@pytest.mark.asyncio
async def test_run_realtime_session_uses_default_voice_for_lb_allocated_sessions(
    monkeypatch: Any,
) -> None:
    """Use the backend default speaker when no profile voice is selected for the hf LB."""
    monkeypatch.setattr(hf_mod, "get_profile_instructions", lambda: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: default)
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", "https://lb.example.test/session")

    captured_update: dict[str, Any] = {}
    handler = HuggingFaceRealtimeHandler(
        ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()),
        speech_ports(),
    )
    handler.client = _make_fake_realtime_client(captured_update=captured_update)

    await handler._run_realtime_session()

    session = captured_update["session"]
    # HF at 16 kHz passes None so the backend uses its optimal default (16 kHz).
    assert session["audio"]["input"]["format"]["rate"] is None
    assert session["audio"]["output"]["format"]["rate"] is None
    assert session["audio"]["input"]["transcription"]["language"] == "en"
    assert session["audio"]["output"]["voice"] == HF_DEFAULT_VOICE


def test_huggingface_session_uses_configured_transcription_language(
    monkeypatch: Any,
) -> None:
    """Hugging Face realtime sessions should forward the configured transcription language."""
    monkeypatch.setattr(config, "REALTIME_TRANSCRIPTION_LANGUAGE", "zh")
    handler = HuggingFaceRealtimeHandler(
        ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()),
        speech_ports(),
    )

    session = handler._get_session_config([])

    assert session["audio"]["input"]["transcription"]["language"] == "zh"


@pytest.mark.asyncio
async def test_run_realtime_session_passes_allocated_session_query(
    monkeypatch: Any,
) -> None:
    """Hugging Face sessions must forward the allocated session token to the websocket connect call."""
    monkeypatch.setattr(hf_mod, "get_profile_instructions", lambda: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: default)
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])

    captured_connect: dict[str, Any] = {}
    handler = HuggingFaceRealtimeHandler(
        ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()),
        speech_ports(),
    )
    handler.client = _make_fake_realtime_client(captured_connect=captured_connect)
    handler._realtime_connect_query = {"session_token": "abc123"}

    await handler._run_realtime_session()

    assert "model" not in captured_connect
    assert captured_connect["extra_query"] == {"session_token": "abc123"}


@pytest.mark.asyncio
async def test_run_realtime_session_raises_the_receive_limit(monkeypatch: Any) -> None:
    """The server echoes image data URLs back; 1 MiB (the websockets default) closed with 1009."""
    monkeypatch.setattr(hf_mod, "get_profile_instructions", lambda: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: default)
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])

    captured_connect: dict[str, Any] = {}
    handler = HuggingFaceRealtimeHandler(
        ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()),
        speech_ports(),
    )
    handler.client = _make_fake_realtime_client(captured_connect=captured_connect)

    await handler._run_realtime_session()

    assert captured_connect["websocket_connection_options"] == {
        "max_size": 16 * 2**20,
        "compression": None,  # no permessage-deflate (11-22)
    }


@pytest.mark.parametrize(
    ("hf_token", "expected_api_key"), [(None, "DUMMY"), ("hf-secret", "hf-secret")]
)
@pytest.mark.asyncio
async def test_build_realtime_client_local_uses_explicit_hf_token_only(
    monkeypatch: Any,
    hf_token: str | None,
    expected_api_key: str,
) -> None:
    """Local websocket mode must never forward cached Hugging Face credentials."""
    client_kwargs: dict[str, Any] = {}

    def _no_allocator(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("session allocator should not be called in direct websocket mode")

    monkeypatch.setattr(hf_mod, "AsyncOpenAI", _fake_openai_client(client_kwargs))
    monkeypatch.setattr(hf_mod.httpx, "AsyncClient", _no_allocator)
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", "https://lb.example.test/session")
    monkeypatch.setattr(config, "HF_TOKEN", hf_token)
    monkeypatch.setattr(hf_mod, "get_token", lambda: "hf-cached")
    monkeypatch.setattr(
        config,
        "HF_REALTIME_WS_URL",
        "ws://127.0.0.1:8765/v1/realtime?session_token=abc123&model=ignored-by-sdk",
    )

    handler = HuggingFaceRealtimeHandler(
        ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()),
        speech_ports(),
    )

    client = await handler._build_realtime_client()

    assert client is not None
    assert client_kwargs["api_key"] == expected_api_key
    assert client_kwargs["base_url"] == "http://127.0.0.1:8765/v1"
    assert client_kwargs["websocket_base_url"] == "ws://127.0.0.1:8765/v1"
    assert handler._realtime_connect_query == {"session_token": "abc123"}


@pytest.mark.parametrize(
    (
        "hf_token",
        "cached_token",
        "hardware_id",
        "status_error",
        "expected_header",
        "expected_api_key",
        "expected_payload",
    ),
    [
        (
            "hf-secret",
            "hf-cached",
            "0123456789abcdef",
            None,
            {
                "User-Agent": "reachy-mini-conversation-app",
                "X-Reachy-Mini-Authorization": "Bearer hf-secret",
            },
            "hf-secret",
            {"hardware_id": "0123456789abcdef"},
        ),
        (
            None,
            "hf-cached",
            None,
            None,
            {
                "User-Agent": "reachy-mini-conversation-app",
                "X-Reachy-Mini-Authorization": "Bearer hf-cached",
            },
            "hf-cached",
            {},
        ),
        (
            None,
            None,
            None,
            None,
            {"User-Agent": "reachy-mini-conversation-app"},
            "DUMMY",
            {},
        ),
        (
            None,
            None,
            None,
            TimeoutError("status unavailable"),
            {"User-Agent": "reachy-mini-conversation-app"},
            "DUMMY",
            {},
        ),
    ],
)
@pytest.mark.asyncio
async def test_build_realtime_client_deployed_resolves_hf_token(
    monkeypatch: Any,
    caplog: pytest.LogCaptureFixture,
    hf_token: str | None,
    cached_token: str | None,
    hardware_id: str | None,
    status_error: Exception | None,
    expected_header: dict[str, str],
    expected_api_key: str,
    expected_payload: dict[str, str],
) -> None:
    """Deployed allocation reports available credentials and robot identity."""
    client_kwargs: dict[str, Any] = {}
    posts: list[tuple[str, dict[str, str] | None, dict[str, str] | None]] = []
    connect_url = "wss://hf.example.test/v1/realtime?session_token=allocated"
    monkeypatch.setattr(hf_mod, "AsyncOpenAI", _fake_openai_client(client_kwargs))
    monkeypatch.setattr(hf_mod.httpx, "AsyncClient", _fake_allocator(connect_url, posts))
    monkeypatch.setattr(config, "HF_REALTIME_CONNECTION_MODE", "deployed")
    monkeypatch.setattr(config, "HF_REALTIME_SESSION_URL", "https://lb.example.test/session")
    # A stale local URL must be ignored in deployed mode.
    monkeypatch.setattr(config, "HF_REALTIME_WS_URL", "ws://127.0.0.1:8765/v1/realtime")
    monkeypatch.setattr(config, "HF_TOKEN", hf_token)
    monkeypatch.setattr(hf_mod, "get_token", lambda: cached_token)

    reachy_mini = MagicMock()
    reachy_mini.client.get_status.return_value.hardware_id = hardware_id
    if status_error:
        reachy_mini.client.get_status.side_effect = status_error
    handler = HuggingFaceRealtimeHandler(
        ToolDependencies(reachy_mini=reachy_mini, movement_manager=MagicMock()),
        speech_ports(),
    )

    client = await handler._build_realtime_client()

    assert client is not None
    assert posts == [("https://lb.example.test/session", expected_header, expected_payload)]
    reachy_mini.client.get_status.assert_called_once_with(wait=False)
    if status_error:
        assert "Daemon status unavailable for realtime session allocation" in caplog.text
    assert client_kwargs["api_key"] == expected_api_key
    assert client_kwargs["base_url"] == "https://hf.example.test/v1"
    assert client_kwargs["websocket_base_url"] == "wss://hf.example.test/v1"
    assert handler._realtime_connect_query == {"session_token": "allocated"}


@pytest.mark.asyncio
async def test_run_session_emits_completed_transcript(monkeypatch: Any) -> None:
    """A non-empty completed transcript is enqueued as a user message and stops listening."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent(
                "conversation.item.input_audio_transcription.completed",
                transcript="Hello there",
            ),
        ),
    )

    await handler._run_realtime_session()

    assert {"role": "user", "content": "Hello there"} in _messages(_drain(handler))
    handler.deps.movement_manager.set_listening.assert_any_call(False)


@pytest.mark.asyncio
async def test_run_session_skips_empty_completed_transcript(monkeypatch: Any) -> None:
    """An empty completed transcript is ignored but still stops listening."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent(
                "conversation.item.input_audio_transcription.completed",
                transcript="   ",
            ),
        ),
    )

    await handler._run_realtime_session()

    assert [msg for msg in _messages(_drain(handler)) if msg.get("role") == "user"] == []
    handler.deps.movement_manager.set_listening.assert_any_call(False)


@pytest.mark.asyncio
async def test_a_failed_transcription_is_reported_as_activity(monkeypatch: Any) -> None:
    """The companion pairs each user speech window with its item's completion; an item whose
    transcription failed has no completion, so it is reported as its own activity."""
    handler = _session_handler(
        monkeypatch,
        (_FakeEvent("conversation.item.input_audio_transcription.failed", item_id="item_1"),),
    )
    seen: list[tuple[str, Any]] = []
    handler.set_activity_observer(lambda reason, item_id=None: seen.append((reason, item_id)))

    await handler._run_realtime_session()

    assert ("user_transcription_failed", "item_1") in seen
    assert [msg for msg in _messages(_drain(handler)) if msg.get("role") == "user"] == []


@pytest.mark.asyncio
async def test_a_user_turns_item_id_travels_with_its_speech_and_transcript(
    monkeypatch: Any,
) -> None:
    """Who-is-speaking joins a turn's speech window to its transcript by the realtime item_id."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("input_audio_buffer.speech_started", item_id="item_2"),
            _FakeEvent("input_audio_buffer.speech_stopped", item_id="item_2"),
            _FakeEvent(
                "conversation.item.input_audio_transcription.completed",
                item_id="item_2",
                transcript="Hi",
            ),
        ),
    )
    seen: list[tuple[str, Any]] = []
    said: list[tuple[str, str, Any]] = []
    handler.set_activity_observer(lambda reason, item_id=None: seen.append((reason, item_id)))
    handler.set_transcript_observer(
        lambda role, text, final, artifact=None, item_id=None: said.append((role, text, item_id))
    )
    sessions: list[str] = []
    handler.set_session_observer(sessions.append)

    await handler._run_realtime_session()

    for reason in (
        "user_speech_started",
        "user_speech_stopped",
        "user_transcription_completed",
    ):
        assert (reason, "item_2") in seen
    assert ("user", "Hi", "item_2") in said
    assert sessions == ["started"]  # each realtime session, the restarts included


@pytest.mark.asyncio
async def test_run_session_generic_error_is_surfaced(monkeypatch: Any) -> None:
    """A generic realtime error is forwarded to the UI as an assistant message."""
    handler = _session_handler(
        monkeypatch,
        (_FakeEvent("error", error=SimpleNamespace(message="bad", code="server_error")),),
    )

    await handler._run_realtime_session()

    assert {"role": "assistant", "content": "[error] bad"} in _messages(_drain(handler))


@pytest.mark.asyncio
async def test_run_session_commit_empty_error_is_internal(monkeypatch: Any) -> None:
    """A commit-empty error stops listening and is not surfaced to the UI."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent(
                "error",
                error=SimpleNamespace(message="empty", code="input_audio_buffer_commit_empty"),
            ),
        ),
    )

    await handler._run_realtime_session()

    assert _messages(_drain(handler)) == []
    handler.deps.movement_manager.set_listening.assert_any_call(False)


@pytest.mark.asyncio
async def test_run_session_dispatches_valid_tool_call(monkeypatch: Any) -> None:
    """A valid function call starts a background tool and announces it."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent(
                "response.function_call_arguments.done",
                name="dance",
                arguments="{}",
                call_id="c1",
            ),
        ),
    )
    start_tool = AsyncMock(return_value=SimpleNamespace(tool_id="dance-1"))
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", start_tool)

    await handler._run_realtime_session()

    start_tool.assert_awaited_once()
    assert any("Used tool dance" in msg["content"] for msg in _messages(_drain(handler)))


@pytest.mark.asyncio
async def test_run_session_ignores_invalid_tool_call(monkeypatch: Any) -> None:
    """A function call with a non-string name is ignored."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent(
                "response.function_call_arguments.done",
                name=None,
                arguments="{}",
                call_id="c1",
            ),
        ),
    )
    start_tool = AsyncMock()
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", start_tool)

    await handler._run_realtime_session()

    start_tool.assert_not_awaited()
    assert not any("Used tool" in msg["content"] for msg in _messages(_drain(handler)))


# ---------------------------------------------------------------------------
# The tool-call-log brief (2026-10-11): conversation.tool reports
# ---------------------------------------------------------------------------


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


@pytest.mark.asyncio
async def test_run_session_turn_based_tool_call_reports_turn_source(
    monkeypatch: Any,
) -> None:
    """An ordinary user-turn tool call is started with source='turn' and the response id."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent(
                "response.function_call_arguments.done",
                name="dance",
                arguments="{}",
                call_id="c1",
                response_id="resp-7",
            ),
        ),
    )
    start_tool = AsyncMock(return_value=SimpleNamespace(tool_id="dance-1"))
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", start_tool)

    await handler._run_realtime_session()

    kwargs = start_tool.call_args.kwargs
    assert kwargs["source"] == "turn"
    assert kwargs["turn_id"] == "resp-7"


@pytest.mark.asyncio
async def test_receive_without_connection_is_dropped() -> None:
    """A frame received before the connection opens is dropped."""
    handler = _plain_handler()
    handler.connection = None
    await handler.receive((16000, np.zeros(4, dtype=np.int16)))  # must not raise


@pytest.mark.asyncio
async def test_receive_ignores_empty_frame() -> None:
    """An empty audio frame is not forwarded to the realtime buffer."""
    handler = _plain_handler()
    append = AsyncMock()
    handler.connection = SimpleNamespace(input_audio_buffer=SimpleNamespace(append=append))
    await handler.receive((16000, np.array([], dtype=np.int16)))
    append.assert_not_awaited()


@pytest.mark.asyncio
async def test_receive_downmixes_stereo_and_forwards() -> None:
    """A stereo frame is reduced to mono and appended to the realtime buffer."""
    handler = _plain_handler()
    append = AsyncMock()
    handler.connection = SimpleNamespace(input_audio_buffer=SimpleNamespace(append=append))
    stereo = np.array([[1, 10], [2, 20], [3, 30], [4, 40]], dtype=np.int16)
    await handler.receive((16000, stereo))
    append.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_session_speech_started_clears_queue_and_listens(
    monkeypatch: Any,
) -> None:
    """User speech start clears the playback queue and enters listening mode."""
    handler = _session_handler(monkeypatch, (_FakeEvent("input_audio_buffer.speech_started"),))
    clear_queue = MagicMock()
    handler.clear_queue = clear_queue

    await handler._run_realtime_session()

    clear_queue.assert_called_once()
    handler.deps.movement_manager.set_listening.assert_any_call(True)


@pytest.mark.asyncio
async def test_handler_reopens_a_session_after_shutdown(monkeypatch: Any) -> None:
    """A handler that has been shut down can run a second session on the same object.

    Session control closes the realtime session and later reopens it without
    rebuilding the handler (a rebuild once meant a second greeting). Nothing
    upstream exercises shutdown() followed by start_up() on one instance. This pins it down.
    """
    monkeypatch.setattr(hf_mod, "get_profile_instructions", lambda: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: default)
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])

    handler = _plain_handler()

    def _fresh_client() -> Any:
        return _make_fake_realtime_client(events=(_FakeEvent("response.created"),))

    async def _build(self: Any) -> Any:
        return _fresh_client()

    monkeypatch.setattr(type(handler), "_build_realtime_client", _build)

    # First session: opens and ends when the fake connection runs dry.
    await handler.start_up()
    assert handler.connection is None

    # Close it the way the close verb will.
    await handler.shutdown()

    # Second session on the same object.
    await handler.start_up()

    # It tore down cleanly a second time.
    assert handler.tool_manager._lifecycle_tasks == []


class _LiveFakeConn:
    """A fake realtime connection that stays open until `close()` is called.

    `_make_fake_realtime_client`'s FakeConn ends the session itself once its
    `events` run out -- by the time `start_up()` returns, `handler.connection`
    is already `None` (its own `finally` guarantees that), so a `shutdown()`
    called afterward never reaches its `connection.close()` branch. This fake
    keeps the connection idle-but-open so `shutdown()` is the thing that ends
    the session, while `_run_realtime_session` is still parked in `async for`.
    """

    def __init__(self) -> None:
        """Build a connection with no queued events and an open `close()` gate."""
        self.session = SimpleNamespace(update=AsyncMock())
        self.input_audio_buffer = SimpleNamespace(append=AsyncMock())
        self.conversation = SimpleNamespace(
            item=SimpleNamespace(create=AsyncMock(), cancel=AsyncMock())
        )
        self.response = SimpleNamespace(create=AsyncMock())
        self._closed = asyncio.Event()

    async def __aenter__(self) -> "_LiveFakeConn":
        """Support use as an async context manager."""
        return self

    async def __aexit__(self, *_args: Any) -> bool:
        """Propagate any exception raised inside the `async with` block."""
        return False

    async def close(self) -> None:
        """Signal the pending `__anext__` to end the session, like a real close."""
        self._closed.set()

    def __aiter__(self) -> "_LiveFakeConn":
        """Return self as the async iterator."""
        return self

    async def __anext__(self) -> _FakeEvent:
        """Block until closed, the way an idle live websocket would."""
        await self._closed.wait()
        raise StopAsyncIteration


@pytest.mark.asyncio
async def test_handler_reopens_a_session_after_closing_a_live_connection(
    monkeypatch: Any,
) -> None:
    """shutdown() must close a session that is still open, not just a finished one.

    test_handler_reopens_a_session_after_shutdown proves reuse in the natural-end
    case, where the fake connection has already run dry and start_up()'s own
    `finally` has set `self.connection = None` before shutdown() is ever called --
    shutdown()'s `if self.connection: await self.connection.close()` branch never
    runs there. This test keeps the connection open so shutdown() is the thing
    that ends it, concurrently with _run_realtime_session() still awaiting the
    next event -- the situation Task 3's close verb actually faces.
    """
    monkeypatch.setattr(hf_mod, "get_profile_instructions", lambda: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: default)
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])

    handler = _plain_handler()

    live_conns: list[_LiveFakeConn] = []
    build_calls = {"n": 0}

    async def _build(self: Any) -> Any:
        build_calls["n"] += 1
        if build_calls["n"] == 1:
            conn = _LiveFakeConn()
            live_conns.append(conn)

            class _LiveClient:
                realtime = SimpleNamespace(connect=lambda **_kw: conn)

            return _LiveClient()
        # Second session: a session that ends on its own, like the other test.
        return _make_fake_realtime_client(events=(_FakeEvent("response.created"),))

    monkeypatch.setattr(type(handler), "_build_realtime_client", _build)

    # First session: starts in the background and stays open (no queued events).
    connected = _watch_connected(handler)
    task = asyncio.create_task(handler.start_up())
    await asyncio.wait_for(connected.wait(), timeout=1.0)
    assert handler.connection is not None

    # Close it the way the close verb will, while the session is still live.
    await asyncio.wait_for(handler.shutdown(), timeout=1.0)

    # The concurrent _run_realtime_session() must actually unwind and return --
    # start_up() cannot be called again on the same object while it is still running.
    await asyncio.wait_for(task, timeout=1.0)
    assert handler.connection is None

    # Second session on the same object.
    await handler.start_up()

    # It tore down cleanly a second time.
    assert handler.tool_manager._lifecycle_tasks == []


class _ScriptedConn(_LiveFakeConn):
    """A live connection whose events the test pushes while it is open."""

    def __init__(self) -> None:
        """Build a live connection with an empty event queue."""
        super().__init__()
        self.response = SimpleNamespace(create=AsyncMock(), cancel=AsyncMock())
        self._events: asyncio.Queue[Any] = asyncio.Queue()

    def push(self, event: Any) -> None:
        """Deliver one server event to the session."""
        self._events.put_nowait(event)

    async def close(self) -> None:
        """End the session, as a real close does."""
        self._closed.set()
        self._events.put_nowait(None)

    async def __anext__(self) -> Any:
        """Return the next pushed event, or end at close."""
        event = await self._events.get()
        if event is None:
            raise StopAsyncIteration
        return event


# --- the inner monologue: sight notes, written by the companion since 2026-10-17 -----


@pytest.mark.asyncio
async def test_a_text_response_is_never_an_inner_note(monkeypatch: Any) -> None:
    """With notes off the voice service, the app writes no inner transcript at all."""
    from types import SimpleNamespace

    tagged = SimpleNamespace(metadata={"companion": "sight-note"}, conversation_id=None)
    handler = _session_handler(
        monkeypatch,
        events=(
            _FakeEvent("response.created", response=tagged),
            _FakeEvent("response.output_text.done", text="I saw a red mug on the table."),
            _FakeEvent("response.done", response=tagged),
        ),
    )
    seen: list[tuple[str, str, bool]] = []
    handler.set_transcript_observer(
        lambda role, text, final, artifact=None: seen.append((role, text, final))
    )
    await handler._run_realtime_session()
    assert [s for s in seen if s[0] == "inner"] == []


# --- the cold-open brief (2026-10-17): the glance at open against the first reply ----


# --- the companion note (task 11, person recognition): who has joined, who left view --


def test_a_note_needs_a_session() -> None:
    """Without a session there is nothing to note into."""
    handler = _plain_handler()
    handler.connection = None
    with pytest.raises(RuntimeError):
        handler.add_note("x")


# --- reliable search (the companion, 2026-10-09) ---------------------------------------------


# --- the audio cut for spoken artifacts ------------------------------------------------------


def _pcm_delta(*samples: int) -> str:
    return base64.b64encode(np.array(samples, dtype=np.int16).tobytes()).decode("utf-8")


def _frames(handler: HuggingFaceRealtimeHandler) -> list[Any]:
    return [item for item in _drain(handler) if isinstance(item, tuple)]


def _audio(*samples: int) -> _FakeEvent:
    return _FakeEvent("response.output_audio.delta", delta=_pcm_delta(*samples))


def _said(delta: str) -> _FakeEvent:
    return _FakeEvent("response.output_audio_transcript.delta", delta=delta)


def _reply_events(transcript: str, *, audio_first: bool) -> tuple[Any, ...]:
    """One response as speech-to-speech sends it, or with the audio ahead of the transcript."""
    created = _FakeEvent("response.created", response=SimpleNamespace(metadata=None))
    audio = (_audio(1, 2), _audio(3, 4))
    said = (_said(transcript),)
    body = audio + said if audio_first else said + audio
    return (
        created,
        *body,
        _FakeEvent("response.output_audio.done"),
        _FakeEvent("response.output_audio_transcript.done", transcript=transcript),
        _FakeEvent("response.done", response=SimpleNamespace(status="completed", output=[])),
    )


@pytest.mark.asyncio
async def test_a_leaked_tool_call_is_not_executed(monkeypatch: Any) -> None:
    """Spoken "call:stay_quiet{}" starts no tool."""
    handler = _session_handler(monkeypatch, _reply_events("call:stay_quiet{}", audio_first=False))
    start_tool = AsyncMock()
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", start_tool)

    await handler._run_realtime_session()

    start_tool.assert_not_awaited()


class _FakeTool:
    """A registry entry for the tool-name leak tests: counts its runs."""

    def __init__(self, leak_safe: bool) -> None:
        self.leak_safe = leak_safe
        self.runs = 0

    async def __call__(self, deps: Any, **kwargs: Any) -> dict[str, Any]:
        self.runs += 1
        return {"status": "quiet"}


def _leak_session(
    monkeypatch: Any, events: tuple[Any, ...]
) -> tuple[HuggingFaceRealtimeHandler, dict[str, _FakeTool]]:
    """A session whose live registry is stay_quiet (leak_safe), web_search, dance and recall."""
    handler = _session_handler(monkeypatch, events)
    tools = {
        "stay_quiet": _FakeTool(True),
        "web_search": _FakeTool(False),
        "dance": _FakeTool(False),
        "recall": _FakeTool(False),  # the companion's recall is not leak_safe
    }
    specs = [
        {"type": "function", "name": name, "description": "", "parameters": {}} for name in tools
    ]
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: specs)
    give_tools(monkeypatch, dict(tools))
    handler.clear_queue = lambda: None
    return handler, tools


async def _run_with_leaks(handler: HuggingFaceRealtimeHandler) -> None:
    await handler._run_realtime_session()
    await asyncio.sleep(0)  # the leaked calls' own tasks
    await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_first", [False, True])
async def test_a_bare_leak_safe_name_is_cut_run_reported_and_marked(
    monkeypatch: Any, caplog: Any, audio_first: bool
) -> None:
    """20:44:56, 2026-10-17: "stay_quiet" was heard. Now none of it plays; the tool runs
    locally (never start_tool, which owes the server an output); the report says
    "leaked"; and the supervisor is told not to keep it."""
    handler, tools = _leak_session(
        monkeypatch, _reply_events("stay_quiet", audio_first=audio_first)
    )
    reports = _capture_tool_reports(handler)
    seen: list[tuple[Any, ...]] = []
    handler.set_transcript_observer(lambda *args: seen.append(args))
    start_tool = AsyncMock()
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", start_tool)

    with caplog.at_level(logging.WARNING, logger=hf_mod.logger.name):
        await _run_with_leaks(handler)

    assert _frames(handler) == []
    assert "leaked tool call: stay_quiet (underscore name) cut; executed=True" in caplog.messages
    assert tools["stay_quiet"].runs == 1
    start_tool.assert_not_awaited()
    assert [(r["name"], r["status"], r["source"]) for r in reports] == [
        ("stay_quiet", "ok", "leaked")
    ]
    assert seen == [("assistant", "stay_quiet", True, "leaked tool call")]


@pytest.mark.asyncio
async def test_a_barge_in_drops_held_audio(monkeypatch: Any) -> None:
    """Audio still held when the user starts speaking is never released afterwards."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent("response.created", response=SimpleNamespace(metadata=None)),
            _audio(1, 2),
            _FakeEvent("input_audio_buffer.speech_started"),
            _said("Sure"),
        ),
    )
    handler.clear_queue = lambda: None

    await handler._run_realtime_session()

    assert _frames(handler) == []


# --- function call outputs before response.create (2026-10-16) ---------------------


def _ordering_client(events: tuple[Any, ...], sent: list[tuple[str, Any]], handler: Any) -> Any:
    """Build a fake realtime client that records items and response.create calls in order."""

    async def _item_create(**kw: Any) -> None:
        sent.append(("item", kw["item"]))

    async def _response_create(**kw: Any) -> None:
        sent.append(("response.create", kw))
        handler._tracker.error_came()

    class _Conn:
        session = SimpleNamespace(update=AsyncMock())
        input_audio_buffer = SimpleNamespace(append=AsyncMock())
        conversation = SimpleNamespace(
            item=SimpleNamespace(create=_item_create, delete=AsyncMock())
        )
        response = SimpleNamespace(create=_response_create, cancel=AsyncMock())

        def __init__(self) -> None:
            self._events = iter(events)

        async def __aenter__(self) -> "_Conn":
            return self

        async def __aexit__(self, *_args: Any) -> bool:
            return False

        def __aiter__(self) -> "_Conn":
            return self

        async def __anext__(self) -> Any:
            while True:
                try:
                    item = next(self._events)
                except StopIteration:
                    raise StopAsyncIteration
                if callable(item):
                    result = item()
                    if asyncio.iscoroutine(result):
                        await result
                    continue
                return item

    return SimpleNamespace(realtime=SimpleNamespace(connect=lambda **_kw: _Conn()))


def _no_tails(sent: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
    """Return the sent events but the writer's tail creates and deletes."""
    return [
        (kind, payload)
        for kind, payload in sent
        if not is_tail_item(payload.get("id") if isinstance(payload, dict) else payload)
    ]


def _kinds(sent: list[tuple[str, Any]]) -> list[str]:
    """Name each sent event but the tail's: output, line (the user item), filler, create, or item."""
    kinds = []
    for kind, payload in sent:
        if kind == "item" and is_tail_item(payload.get("id")):
            continue
        if kind == "item":
            if payload.get("type") == "function_call_output":
                kinds.append("output")
            elif payload.get("role") == "user":
                kinds.append("line")
            else:
                kinds.append("item")
        elif payload.get("response", {}).get("conversation") == "none":
            kinds.append("filler")
        else:
            assert "_announcement" not in payload  # the marker never reaches the server
            kinds.append("create")
    return kinds


@pytest.mark.asyncio
async def test_a_say_with_no_tool_running_is_one_reply(monkeypatch: Any) -> None:
    """The plain announce path: the user item, then one create, nothing held."""
    sent: list[tuple[str, Any]] = []
    handler = _session_handler(monkeypatch, ())

    async def _say() -> None:
        await handler.say("The timer is done.")
        await asyncio.sleep(0.05)

    handler.client = _ordering_client((_say,), sent, handler)
    await handler._run_realtime_session()

    assert _kinds(sent) == ["line", "create"]
    assert _no_tails(sent)[1][1] == {}


@pytest.mark.asyncio
async def test_a_played_reply_reaches_the_supervisor_without_its_call_markup(
    monkeypatch: Any,
) -> None:
    """2026-10-20: "<call:express{...}/>I'm sorry I'm being glitchy." plays whole, but the
    markup kept in his word-for-word memory taught him to leak more."""
    q = '<|"|>'
    text = f"<call:express{{feeling:{q}shy{q},intensity:0.4}}/>I'm sorry I'm being glitchy."
    handler = _session_handler(monkeypatch, _reply_events(text, audio_first=False))
    handler.clear_queue = lambda: None
    seen: list = []
    handler.set_transcript_observer(
        lambda role, said, final, artifact=None: seen.append((role, said, artifact))
    )

    await handler._run_realtime_session()

    assert _frames(handler) != []  # the audio plays as before
    assert seen == [("assistant", "I'm sorry I'm being glitchy.", None)]


# --- context size (the owner, 2026-10-20: leaks grew with the day's context) -----------------


def test_the_session_size_line_counts_instructions_and_tools() -> None:
    session = {
        "instructions": "x" * 400,
        "tools": [{"type": "function", "name": "look"}],
    }
    tools_chars = len(json.dumps(session["tools"]))
    assert hf_mod.session_size(session) == (
        f"instructions 400 chars, 1 tools {tools_chars} chars, ~{(400 + tools_chars) // 4} tokens"
    )


@pytest.mark.asyncio
async def test_the_session_size_line_is_the_one_the_companions_senses_page_parses(
    monkeypatch: Any, caplog: Any, companion_on: Any
) -> None:
    """The app logs 'Realtime session size: ...'; the companion's context_size regex reads it."""
    handler = _session_handler(monkeypatch, _reply_events("Hello there.", audio_first=False))
    handler.clear_queue = lambda: None
    with caplog.at_level(logging.INFO, logger=hf_mod.logger.name):
        await handler._run_realtime_session()
    from reachy_companion.talk import context_size

    line = next(
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Realtime session size: ")
    )
    parsed = context_size.session_size(line)
    assert parsed is not None and parsed["instructions"] > 0
    assert (
        f"~{(parsed['instructions'] + parsed['tool_chars']) // context_size.CHARS_PER_TOKEN} tokens"
        in line
    )


_PENDING = "Cannot generate a response while function call outputs are pending."


# --- 2026-10-23 08:41: a gesture in a reply that already spoke gets no follow-up ---------
#
# The welcome greeting spoke and called express in one response; express's result says
# "now say your reply", and the follow-up read the context aloud. A response that already
# spoke and only gestured gets no follow-up. Lookups, camera, errors and mixed batches do.


def _response(
    response_id: str, spoken: str = "", calls: tuple[tuple[str, str], ...] = ()
) -> tuple[Any, ...]:
    """One response's events: created, `spoken` as transcript deltas, each (call_id, name), done."""
    events: list[Any] = [_FakeEvent("response.created", response=SimpleNamespace(id=response_id))]
    if spoken:
        events.append(
            _FakeEvent(
                "response.output_audio_transcript.delta",
                delta=spoken,
                response_id=response_id,
            )
        )
    for call_id, name in calls:
        events.append(
            _FakeEvent(
                "response.function_call_arguments.done",
                name=name,
                arguments="{}",
                call_id=call_id,
                response_id=response_id,
            )
        )
    events.append(_FakeEvent("response.done", response=SimpleNamespace(id=response_id)))
    return tuple(events)


@pytest.mark.asyncio
async def test_a_tool_cancelled_with_its_session_sends_nothing_into_the_next(
    monkeypatch: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A cancelled express's result never reaches the next session, but is still reported.

    The real cancel path: shutdown cancels the running express, whose "Tool cancelled" result is
    still queued. The next session drops it: no function_call_output, no create. It is reported
    as cancelled with no session, so the supervisor's counts keep it.
    """

    class _SlowExpress(Tool):
        name = "express"
        description = "a slow express"
        parameters_schema: dict[str, Any] = {"type": "object", "properties": {}}
        needs_response = True

        async def __call__(self, deps: Any, **kwargs: Any) -> dict[str, Any]:
            await asyncio.sleep(60)
            return {"status": "done"}

    monkeypatch.setattr(hf_mod, "get_profile_instructions", lambda: "test")
    monkeypatch.setattr(hf_mod, "get_session_voice", lambda default=HF_DEFAULT_VOICE: default)
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])
    give_tools(monkeypatch, {"express": _SlowExpress()})
    handler = _plain_handler()
    # The manager runs its calls through the registry the ports give it.
    handler.tool_manager._registry_source = lambda: ToolRegistry([_SlowExpress()])
    reports = _capture_tool_reports(handler)
    sent: list[tuple[str, Any]] = []

    async def _settle() -> None:
        await asyncio.sleep(0.1)

    handler.client = _ordering_client(
        (*_response("r1", "", (("c1", "express"),)), _settle), sent, handler
    )
    await handler._run_realtime_session()
    assert _no_tails(sent) == []  # express was still running when the session closed

    with caplog.at_level(logging.INFO):
        handler.client = _ordering_client((_settle, _settle), sent, handler)
        await handler._run_realtime_session()

    assert _no_tails(sent) == []
    assert "dropped a tool result from a closed session: express (c1)" in caplog.text
    assert [(r["name"], r["status"], r["session"]) for r in reports] == [
        ("express", "cancelled", False)
    ]


@pytest.mark.asyncio
async def test_an_empty_turn_that_cut_his_reply_mid_way_gets_the_reply_again(
    monkeypatch: Any,
) -> None:
    """11-03 19:39-19:42: VAD fired on no speech 1-3 s into his reply; the reply was dropped
    and silence followed. Now an empty transcript after a mid-reply cut asks for a reply.
    """
    # the review (11-03): a reply the server made for the empty turn is the only one
    answered = _FakeEvent("response.created", response=SimpleNamespace(metadata=None))
    cases = (
        (3.0, "", (), 1),
        (0.1, "", (), 0),
        (3.0, "yes", (), None),
        (3.0, "", (answered,), 0),
    )
    for left, transcript, between, want in cases:
        sent: list[tuple[str, Any]] = []
        handler = _session_handler(monkeypatch, ())
        handler.clear_queue = lambda left=left: (6.0, left)

        async def _settle() -> None:
            await asyncio.sleep(0.1)

        handler.client = _ordering_client(
            (
                _FakeEvent("input_audio_buffer.speech_started", item_id="u1"),
                *between,
                _FakeEvent(
                    "conversation.item.input_audio_transcription.completed",
                    item_id="u1",
                    transcript=transcript,
                ),
                _settle,
            ),
            sent,
            handler,
        )
        await handler._run_realtime_session()
        creates = [k for k, _ in sent if k == "response.create"]
        if want is not None:
            assert len(creates) == want, (left, transcript)


# --- the session across closes and reconnects (the companion's AppSession.tla, 11-07) --------


class _SessionConn(_ScriptedConn):
    """A live connection the test drives: events, probes (callables run in the receiver), a drop.

    `no_frame`: our close gets no close frame back, and the receiver's loop raises
    ConnectionClosedError, as the server did 2 of 73 times (11-05 11:01:03 and 16:11:13).
    """

    def __init__(self, no_frame: bool = False) -> None:
        """Build a live connection; `no_frame` makes our close end it with an error."""
        super().__init__()
        self.no_frame = no_frame

    def drop(self) -> None:
        """Drop the session as the server does: no close frame received or sent."""
        self._events.put_nowait(ConnectionClosedError(None, None))

    async def close(self) -> None:
        """End the session, cleanly or, with `no_frame`, as a dropped connection."""
        self._closed.set()
        self._events.put_nowait(ConnectionClosedError(None, None) if self.no_frame else None)

    async def __anext__(self) -> Any:
        """Return the next pushed event, run a pushed probe, or end at close or a drop."""
        while True:
            event = await self._events.get()
            if event is None:
                raise StopAsyncIteration
            if isinstance(event, BaseException):
                raise event
            if not callable(event):
                return event
            result = event()
            if asyncio.iscoroutine(result):
                await result

    async def processed(self) -> None:
        """Return once the receiver has handled every event pushed before this call."""
        reached = asyncio.Event()
        self.push(reached.set)
        await asyncio.wait_for(reached.wait(), timeout=1.0)


def _reconnect_handler(
    monkeypatch: Any, *, no_frame: bool = False
) -> tuple[HuggingFaceRealtimeHandler, list[_SessionConn]]:
    """Build a handler whose every connect opens a new _SessionConn, recorded in order."""
    handler = _session_handler(monkeypatch, ())
    conns: list[_SessionConn] = []

    def _connect(**_kw: Any) -> _SessionConn:
        conn = _SessionConn(no_frame=no_frame and not conns)
        conns.append(conn)
        if len(conns) > 1 and no_frame:
            conn._events.put_nowait(None)  # a later session ends at once
        return conn

    client = SimpleNamespace(realtime=SimpleNamespace(connect=_connect))
    handler.client = client

    async def _build(self: Any) -> Any:
        return client

    monkeypatch.setattr(type(handler), "_build_realtime_client", _build)
    return handler, conns


async def _session(handler: HuggingFaceRealtimeHandler) -> asyncio.Task[None]:
    """Run one _run_realtime_session, as start_up does once per connect, until it is connected."""
    connected = _watch_connected(handler)
    task = asyncio.create_task(handler._run_realtime_session())
    await asyncio.wait_for(connected.wait(), timeout=1.0)
    return task


async def _dropped(handler: HuggingFaceRealtimeHandler, conn: _SessionConn, task: Any) -> None:
    """Drop the session and let it unwind as start_up's finally does."""
    conn.drop()
    with pytest.raises(ConnectionClosedError):
        await asyncio.wait_for(task, timeout=1.0)
    handler.connection = None


def _creates(conn: _SessionConn) -> list[dict[str, Any]]:
    return [c.kwargs for c in conn.response.create.await_args_list]


def _announced(conn: _SessionConn) -> list[str]:
    return [
        c.kwargs["item"]["content"][0]["text"]
        for c in conn.conversation.item.create.await_args_list
        if not is_tail_item(c.kwargs["item"].get("id"))
    ]


async def _only_the_marker_is_sent(handler: HuggingFaceRealtimeHandler, conn: _SessionConn) -> None:
    """Say a marker and wait for its create: every create before it in this session is stale."""
    await handler.say("marker")
    for _ in range(200):
        if conn.response.create.await_count and "marker" in _announced(conn):
            break
        await asyncio.sleep(0)
    assert _announced(conn) == ["marker"]
    assert len(_creates(conn)) == 1


_RESPONSE_CREATED = _FakeEvent("response.created", response=SimpleNamespace(metadata=None))


@pytest.mark.asyncio
async def test_close_with_no_close_frame_opens_no_new_session(monkeypatch: Any) -> None:
    """M1: a close that gets no close frame opens no new session.

    start_up's retry opened one with the gate closed (11-05 11:01:03 and 16:11:13). The
    console's loop reconnects, after the gate.
    """
    handler, conns = _reconnect_handler(monkeypatch, no_frame=True)
    started: list[str] = []
    handler.set_session_observer(started.append)

    connected = _watch_connected(handler)
    task = asyncio.create_task(handler.start_up())
    await asyncio.wait_for(connected.wait(), timeout=1.0)
    await handler.shutdown()
    with contextlib.suppress(ConnectionClosedError):
        await asyncio.wait_for(task, timeout=5.0)

    assert len(conns) == 1
    assert started.count("started") == 1


@pytest.mark.asyncio
async def test_a_close_with_no_close_frame_is_not_a_backend_failure(
    monkeypatch: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Our own close missing its close frame ends start_up quietly.

    The companion's log scans count a warning or a raised error here as the backend failing.
    """
    handler, _conns = _reconnect_handler(monkeypatch, no_frame=True)
    connected = _watch_connected(handler)
    task = asyncio.create_task(handler.start_up())
    await asyncio.wait_for(connected.wait(), timeout=1.0)
    with caplog.at_level(logging.INFO, logger=hf_mod.__name__):
        await handler.shutdown()
        await asyncio.wait_for(task, timeout=5.0)  # returns, does not raise

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.asyncio
async def test_close_while_the_client_is_built_opens_no_session(monkeypatch: Any) -> None:
    """A close that lands during the POST /session that builds the client opens nothing."""
    handler, conns = _reconnect_handler(monkeypatch)
    building, built = asyncio.Event(), asyncio.Event()
    client = handler.client

    async def _slow_build(self: Any) -> Any:
        building.set()
        await built.wait()
        return client

    monkeypatch.setattr(type(handler), "_build_realtime_client", _slow_build)
    task = asyncio.create_task(handler.start_up())
    await asyncio.wait_for(building.wait(), timeout=1.0)
    await handler.shutdown()
    built.set()
    for _ in range(50):
        await asyncio.sleep(0)
    if not task.done():  # the session it opened: end it, to fail on the count below
        for conn in conns:
            await conn.close()
    await asyncio.wait_for(task, timeout=1.0)

    assert conns == []


@pytest.mark.asyncio
async def test_request_reply_between_sessions_is_not_sent_in_the_next(monkeypatch: Any) -> None:
    """request_reply has no connection check: one asked between sessions waited for the next."""
    handler, conns = _reconnect_handler(monkeypatch)
    first = await _session(handler)
    await handler.shutdown()
    await asyncio.wait_for(first, timeout=1.0)

    assert await handler.request_reply() is True  # queued with no session
    monkeypatch.setattr(response_tracker, "RESPONSE_DEADLINE_SECONDS", 0)
    second = await _session(handler)
    await _only_the_marker_is_sent(handler, conns[1])
    await conns[1].close()
    await asyncio.wait_for(second, timeout=1.0)


@pytest.mark.asyncio
async def test_the_reconnect_drains_the_queue_like_a_close(monkeypatch: Any) -> None:
    """An announcement queued at a drop is not sent in the next session.

    The companion's speaker sees the gap and says it again (speaker.py), so sending it too would
    voice it twice.
    """
    handler, conns = _reconnect_handler(monkeypatch)
    first = await _session(handler)
    conns[0].push(_RESPONSE_CREATED)
    await conns[0].processed()
    await handler.say("first")  # the sender takes it and waits behind the response
    await asyncio.sleep(0)
    await handler.say("The timer is done.")  # this one stays queued
    await _dropped(handler, conns[0], first)
    monkeypatch.setattr(response_tracker, "RESPONSE_DEADLINE_SECONDS", 0)

    second = await _session(handler)
    await _only_the_marker_is_sent(handler, conns[1])
    await conns[1].close()
    await asyncio.wait_for(second, timeout=1.0)


@pytest.mark.asyncio
async def test_a_bare_tag_then_words_in_the_next_delta_is_spoken_whole(
    monkeypatch: Any,
) -> None:
    """The review: a finished tag is judged with the words that follow it."""
    text = "<stay_quiet/> Sure, it leaves at three."
    handler, tools = _leak_session(
        monkeypatch,
        (
            _FakeEvent("response.created", response=SimpleNamespace(metadata=None)),
            _said("<stay_quiet/>"),
            _audio(1, 2),
            _said(" Sure, it leaves at three."),
            _audio(3, 4),
            _FakeEvent("response.output_audio_transcript.done", transcript=text),
        ),
    )
    seen: list[tuple[Any, ...]] = []
    handler.set_transcript_observer(lambda *args: seen.append(args))

    await _run_with_leaks(handler)

    assert len(_frames(handler)) == 2
    assert tools["stay_quiet"].runs == 0
    assert seen == [("assistant", "Sure, it leaves at three.", True, None)]


def test_the_session_config_keeps_when_the_companions_block_was_read(monkeypatch: Any) -> None:
    """11-07: the steady time taken just before the instructions (the companion's block) are
    read for a new session, so the session's start can say it; None before any."""
    monkeypatch.setattr(hf_mod.time, "monotonic", lambda: 777.0)
    handler = HuggingFaceRealtimeHandler(
        ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()),
        speech_ports(),
    )
    assert handler.memory_read_at is None
    handler._get_session_config([])
    assert handler.memory_read_at == 777.0


# --- the companion's interrupt cancels the reply still generating (11-08) ----------------------


def _cancel_case_delta(response_id: str, *samples: int) -> _FakeEvent:
    return _FakeEvent(
        "response.output_audio.delta",
        delta=_pcm_delta(*samples),
        response_id=response_id,
    )


def _cancel_case_event(event_type: str, response_id: str) -> _FakeEvent:
    return _FakeEvent(
        event_type,
        response=SimpleNamespace(id=response_id, metadata=None, status="completed", output=[]),
    )


def _cancel_case_samples(handler: HuggingFaceRealtimeHandler) -> list[list[int]]:
    return [frame[1].reshape(-1).tolist() for frame in _frames(handler)]


@pytest.mark.asyncio
async def test_an_interrupt_cancels_the_reply_still_generating(
    monkeypatch: Any,
) -> None:
    """The companion's reminder stop: none of the reply's audio after it plays.

    The server is told to cancel the reply, and the next reply plays as usual.
    """
    cancels: list[AsyncMock] = []
    holder: dict[str, HuggingFaceRealtimeHandler] = {}

    async def interrupt() -> None:
        handler = holder["handler"]
        cancel = AsyncMock()
        handler.connection.response.cancel = cancel  # type: ignore[union-attr]
        cancels.append(cancel)
        await handler.cancel_response()

    events = (
        _cancel_case_event("response.created", "r1"),
        _said("Time for a short break."),
        _cancel_case_delta("r1", 1, 2),
        interrupt,
        _cancel_case_delta("r1", 3, 4),
        _FakeEvent(
            "response.output_audio_transcript.done",
            transcript="Time for a short break.",
        ),
        _cancel_case_event("response.done", "r1"),
        _cancel_case_event("response.created", "r2"),
        _said("Hello."),
        _cancel_case_delta("r2", 5, 6),
        _FakeEvent("response.output_audio_transcript.done", transcript="Hello."),
        _cancel_case_event("response.done", "r2"),
    )
    handler = _session_handler(monkeypatch, events)
    holder["handler"] = handler
    handler.clear_queue = lambda: None

    await handler._run_realtime_session()

    played = _cancel_case_samples(handler)
    assert [3, 4] not in played
    assert [5, 6] in played
    assert cancels and cancels[0].await_count == 1


@pytest.mark.asyncio
async def test_an_interrupt_with_no_reply_generating_cancels_nothing() -> None:
    """A response.cancel with nothing live could only land on the next reply."""
    handler = _plain_handler()
    handler.connection = AsyncMock()
    await handler.cancel_response()
    handler.connection.response.cancel.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_interrupt_drops_deltas_that_carry_no_response_id(
    monkeypatch: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """The interrupted reply's rest is dropped whether or not its deltas name a response.

    The count dropped is logged once, with no text.
    """
    holder: dict[str, HuggingFaceRealtimeHandler] = {}

    async def interrupt() -> None:
        await holder["handler"].cancel_response()

    def bare(*samples: int) -> _FakeEvent:
        return _FakeEvent("response.output_audio.delta", delta=_pcm_delta(*samples))

    events = (
        _cancel_case_event("response.created", "r1"),
        _said("Time for a short break."),
        bare(1, 2),
        interrupt,
        bare(3, 4),
        bare(7, 8),
        _FakeEvent(
            "response.output_audio_transcript.done",
            transcript="Time for a short break.",
        ),
        _cancel_case_event("response.done", "r1"),
        _cancel_case_event("response.created", "r2"),
        _said("Hello."),
        bare(5, 6),
        _FakeEvent("response.output_audio_transcript.done", transcript="Hello."),
        _cancel_case_event("response.done", "r2"),
    )
    handler = _session_handler(monkeypatch, events)
    holder["handler"] = handler
    handler.clear_queue = lambda: None

    with caplog.at_level(logging.INFO, logger=response_tracker.__name__):
        await handler._run_realtime_session()

    played = _cancel_case_samples(handler)
    assert [3, 4] not in played and [7, 8] not in played
    assert [5, 6] in played
    counts = [r.getMessage() for r in caplog.records if "audio deltas" in r.getMessage()]
    assert counts == ["interrupt: dropped 2 audio deltas of the cancelled response"]


@pytest.mark.asyncio
async def test_a_cancelled_reply_that_promised_a_lookup_gets_no_nudge(
    monkeypatch: Any,
) -> None:
    """A stopped reply said "let me check" and called nothing: no missed-call note follows."""
    holder: dict[str, HuggingFaceRealtimeHandler] = {}
    sent: list[tuple[str, Any]] = []

    async def interrupt() -> None:
        await holder["handler"].cancel_response()

    events = (
        _FakeEvent("response.created", response=SimpleNamespace(id="r1")),
        _FakeEvent(
            "response.output_audio_transcript.delta",
            delta="Let me check.",
            response_id="r1",
        ),
        interrupt,
        _FakeEvent(
            "response.output_audio_transcript.done",
            transcript="Let me check.",
            response_id="r1",
        ),
        _FakeEvent("response.done", response=SimpleNamespace(id="r1", status="cancelled")),
        lambda: asyncio.sleep(0.05),
    )
    handler = _session_handler(monkeypatch, ())
    holder["handler"] = handler
    handler.client = _ordering_client(events, sent, handler)
    await handler._run_realtime_session()
    assert _kinds(sent) == []


# --- the leaked reply's scrub (11-11: a leak kept in the backend's history brings the next) ---


# --- thoughts (the companion, 11-12): a message from afar, answered in writing ----------


# --- each response by its id (route all, Unit 7: ConvoAll rule 6) ---------------------------


async def _settle(n: int = 50) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


# --- the moment thinker's line (the next-exchange line, rules 5-10) and rule 14 -----------------

_ACT = "If she answers, react to it first."


@pytest.mark.asyncio
async def test_an_unfinished_transcript_sends_its_activity_report_and_no_text(
    monkeypatch: Any,
) -> None:
    """A user_transcription_delta event reports activity and sends no text to the transcript observer."""
    handler = _session_handler(
        monkeypatch,
        (
            _FakeEvent(
                "conversation.item.input_audio_transcription.delta",
                item_id="item-1",
                delta="Hey",
            ),
        ),
    )
    reasons: list[str] = []
    handler.set_activity_observer(reasons.append)
    sent: list[tuple[Any, ...]] = []
    handler.set_transcript_observer(lambda *args, **kwargs: sent.append(args))

    await handler._run_realtime_session()

    assert "user_transcription_delta" in reasons
    assert sent == []
    assert _messages(_drain(handler)) == []


def _answers_session(
    monkeypatch: Any, steps: tuple[Any, ...]
) -> tuple[Any, list[tuple[str, str | None]]]:
    """Build a session whose assistant finals are recorded as (text, answers)."""
    handler = _session_handler(monkeypatch, ())
    got: list[tuple[str, str | None]] = []

    def observer(role, text, final, artifact, item_id=None, thought=None, answers=None) -> None:
        if role == "assistant":
            got.append((text, answers))

    handler.set_transcript_observer(observer)
    handler.client = _make_fake_realtime_client(events=steps)
    return handler, got


def _turn_and_reply(item: str, rid: str, said: str) -> tuple[Any, ...]:
    return (
        _FakeEvent("input_audio_buffer.speech_started", item_id=item),
        _FakeEvent(
            "conversation.item.input_audio_transcription.completed", item_id=item, transcript="Hi"
        ),
        _FakeEvent("response.created", response=SimpleNamespace(id=rid)),
        _FakeEvent("response.output_audio_transcript.done", transcript=said, response_id=rid),
        _FakeEvent("response.done", response=SimpleNamespace(id=rid, usage=None)),
    )


@pytest.mark.asyncio
async def test_his_transcript_carries_the_item_it_answered(monkeypatch: Any) -> None:
    """Rule 5: his reply carries the item it answered.

    Rule 5: his reply to a person's turn carries that turn's item as `answers`, looked up by the
    transcript's own response id; a barge-in's cut reply too (its transcript.done comes before its
    done).
    """
    handler, got = _answers_session(
        monkeypatch,
        _turn_and_reply("i1", "r1", "Hello.")
        + (
            _FakeEvent("input_audio_buffer.speech_started", item_id="i2"),
            _FakeEvent(
                "conversation.item.input_audio_transcription.completed",
                item_id="i2",
                transcript="So",
            ),
            _FakeEvent("response.created", response=SimpleNamespace(id="r2")),
            _FakeEvent(
                "response.output_audio_transcript.done", transcript="Well, I", response_id="r2"
            ),
            _FakeEvent(
                "response.done", response=SimpleNamespace(id="r2", status="cancelled", usage=None)
            ),
        ),
    )
    await handler._run_realtime_session()
    assert got == [("Hello.", "i1"), ("Well, I", "i2")]


@pytest.mark.asyncio
async def test_a_say_or_request_reply_after_the_reply_carries_no_item(monkeypatch: Any) -> None:
    """Rule 5: a plain create's response answers no item.

    Rule 5: a plain create's response after his reply (say(), request_reply) answers no item; nor
    does one created during a person's open turn, before its transcript.
    """
    handler, got = _answers_session(
        monkeypatch,
        _turn_and_reply("i1", "r1", "Hello.")
        + (
            _FakeEvent("response.created", response=SimpleNamespace(id="r2")),
            _FakeEvent(
                "response.output_audio_transcript.done", transcript="A reminder.", response_id="r2"
            ),
            _FakeEvent("response.done", response=SimpleNamespace(id="r2", usage=None)),
            _FakeEvent("input_audio_buffer.speech_started", item_id="i2"),
            _FakeEvent("response.created", response=SimpleNamespace(id="r3")),
            _FakeEvent(
                "response.output_audio_transcript.done", transcript="Another.", response_id="r3"
            ),
            _FakeEvent("response.done", response=SimpleNamespace(id="r3", usage=None)),
        ),
    )
    await handler._run_realtime_session()
    assert got == [("Hello.", "i1"), ("A reminder.", None), ("Another.", None)]


