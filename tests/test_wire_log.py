"""The app's switch for the wire log: which path, how long, and the tap that is off without a path.

The log itself is the companion's (reachy_companion.speech.wire_log), and its tests are there.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from reachy_companion.speech import connection

from reachy_mini_conversation_app import wire_log
from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from speech_support import speech_ports


def _rows(path: Path) -> list[tuple[Any, ...]]:
    db = sqlite3.connect(path)
    try:
        return db.execute(
            "SELECT dir, type, item_id, response_id, size, z, blob, instr_blob FROM events ORDER BY id"
        ).fetchall()
    finally:
        db.close()


class _Conn:
    """A fake realtime connection: namespaces of async calls and a scripted event stream."""

    def __init__(self, events: list[Any]) -> None:
        self.calls: list[tuple[str, Any]] = []

        def ns(name: str, *methods: str) -> SimpleNamespace:
            async def make(m: str, *a: Any, **kw: Any) -> None:
                self.calls.append((f"{name}.{m}", kw))

            return SimpleNamespace(
                **{m: (lambda *a, _m=m, **kw: make(_m, *a, **kw)) for m in methods}
            )

        self.session = ns("session", "update")
        self.conversation = SimpleNamespace(
            item=ns("conversation.item", "create", "delete", "truncate")
        )
        self.response = ns("response", "create", "cancel")
        self.input_audio_buffer = ns("input_audio_buffer", "append")
        self._events = events

    def __aiter__(self) -> Any:
        """Iterate the scripted events."""

        async def gen() -> Any:
            for e in self._events:
                yield e

        return gen()


def test_retention_follows_the_companions_turn_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One setting for how long talk is kept: the companion's turn retention, from its setting file."""
    from test_companion import _kept_days

    _kept_days(monkeypatch, tmp_path, 30)
    assert wire_log.retention_days() == 30


def test_off_unless_its_path_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests and a Mac run record nothing: the log starts only when its env path is set."""
    monkeypatch.delenv(wire_log.ENV, raising=False)
    assert wire_log.from_env() is None
    monkeypatch.setenv(wire_log.ENV, "off")
    assert wire_log.from_env() is None

    async def tapped_while_off() -> Any:
        async with wire_log.tap(_Conn([])) as conn:
            return conn

    assert isinstance(asyncio.run(tapped_while_off()), _Conn)


@pytest.mark.asyncio
async def test_the_session_closes_when_the_block_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A session.update that raises before the receive loop still closes the session row."""
    path = tmp_path / "wire.db"
    monkeypatch.setenv(wire_log.ENV, str(path))
    monkeypatch.setattr(wire_log, "_LOG", None)
    with pytest.raises(RuntimeError):
        async with wire_log.tap(_Conn([])) as conn:
            await conn.session.update(session={"instructions": "x"})
            raise RuntimeError("session.update refused")
    log = wire_log.from_env()
    assert log is not None
    log.flush()
    db = sqlite3.connect(path)
    assert db.execute("SELECT closed_at IS NOT NULL FROM sessions").fetchall() == [(1,)]
    monkeypatch.setattr(wire_log, "_LOG", None)


@pytest.mark.asyncio
async def test_the_handlers_session_is_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The real session path, its connect tapped: its session.update and events reach the log."""
    path = tmp_path / "wire.db"
    monkeypatch.setenv(wire_log.ENV, str(path))
    monkeypatch.setattr(wire_log, "_LOG", None)
    transcript = "conversation.item.input_audio_transcription.completed"
    event = SimpleNamespace(type=transcript, item_id="u1", transcript="hello")

    async def build_client(*_settings: object) -> tuple[Any, dict[str, str]]:
        opened = contextlib.nullcontext(_Conn([event]))
        return SimpleNamespace(realtime=SimpleNamespace(connect=lambda **_: opened)), {}

    monkeypatch.setattr(connection, "build_client", build_client)
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    await HuggingFaceRealtimeHandler(deps, speech_ports()).start_up()
    log = wire_log.from_env()
    assert log is not None
    log.flush()
    kinds = [(r[0], r[1]) for r in _rows(path)]
    assert ("out", "session.update") in kinds
    assert ("in", transcript) in kinds
    monkeypatch.setattr(wire_log, "_LOG", None)
