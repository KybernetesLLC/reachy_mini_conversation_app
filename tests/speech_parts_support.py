"""What the tests of the parts that decide a reply share: a clock of their own, and fakes.

A test marked `in_instant_time` runs on a loop whose time passes only while every task waits, so a
wait of 30 seconds costs nothing and always ends at the same moment.
"""

from __future__ import annotations

import asyncio
import functools
import selectors
import time
from collections.abc import Callable, Coroutine
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import MagicMock, patch

import numpy as np
from reachy_companion.speech.speech_ports import AudioFrame, ResponseRequest
from reachy_companion.speech.tool import Tool, ToolDependencies, ToolResult
from reachy_companion.speech.tool_registry import ToolRegistry

SAMPLE_RATE = 16000


class NothingWillHappenError(RuntimeError):
    """Every task waits, and no timer is set."""


class _InstantSelector(selectors.DefaultSelector):
    """A selector that moves the clock to the next timer in place of waiting for it."""

    def __init__(self) -> None:
        super().__init__()
        self.now_seconds = 1000.0

    def select(self, timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
        ready = super().select(0)
        if not ready:
            if timeout is None:
                raise NothingWillHappenError
            self.now_seconds += max(0.0, timeout)
        return ready


class _InstantLoop(asyncio.SelectorEventLoop):
    """An event loop on the selector's clock."""

    def __init__(self) -> None:
        self.instant_selector = _InstantSelector()
        super().__init__(self.instant_selector)

    def time(self) -> float:
        return self.instant_selector.now_seconds


def in_instant_time(
    test: Callable[..., Coroutine[Any, Any, None]],
) -> Callable[..., None]:
    """Run an async test on a clock that jumps to the next thing due."""

    @functools.wraps(test)
    def run(*args: Any, **kwargs: Any) -> None:
        loop = _InstantLoop()
        try:
            with (
                patch.object(time, "monotonic", loop.time),
                patch.object(time, "perf_counter", loop.time),
            ):
                loop.run_until_complete(_with_no_task_left(test(*args, **kwargs)))
        finally:
            loop.close()

    return run


async def _with_no_task_left(test: Coroutine[Any, Any, None]) -> None:
    """Run a test, then end the tasks it started."""
    try:
        await test
    finally:
        left = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        for task in left:
            task.cancel()
        await asyncio.gather(*left, return_exceptions=True)


async def settle() -> None:
    """Let every task that can run now run."""
    await asyncio.sleep(0.001)


class FakeTool(Tool):
    """A tool that keeps the arguments of each of its runs."""

    _auto_register: ClassVar[bool] = False
    description = "A test's tool."
    parameters_schema: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

    def __init__(self, name: str, *, leak_safe: bool = False, kind: str | None = None) -> None:
        self.name = name
        self.leak_safe = leak_safe  # type: ignore[misc]  # a class's own in a real tool
        self.kind = kind  # type: ignore[misc, assignment]  # as above
        self.runs: list[dict[str, Any]] = []
        self.failure: Exception | None = None

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> ToolResult:
        self.runs.append(kwargs)
        if self.failure is not None:
            raise self.failure
        return {"ok": True}


def tool_dependencies() -> ToolDependencies:
    """Return what a tool is handed, with no robot behind it."""
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())


def registry_of(*tools: FakeTool) -> Callable[[], ToolRegistry]:
    """Return the port that gives the registry of these tools."""
    registry = ToolRegistry(tools)
    return lambda: registry


def frame(*samples: int) -> AudioFrame:
    """Return one piece of sound."""
    return SAMPLE_RATE, np.array([samples], dtype=np.int16)


class FakeConnection:
    """A realtime connection that keeps what is sent on it, in order.

    Attributes:
        sent: Each send: ("create", its request), ("item", the item) or ("delete", the item's id).
        failures: What each kind of send raises, by its name.
    """

    def __init__(self) -> None:
        self.sent: list[tuple[str, Any]] = []
        self.failures: dict[str, Exception] = {}
        self.on_create: Callable[[ResponseRequest], object] = lambda _request: None
        self.response = SimpleNamespace(create=self._create_response)
        self.conversation = SimpleNamespace(
            item=SimpleNamespace(create=self._create_item, delete=self._delete_item)
        )

    def kinds(self) -> list[str]:
        """Return the kinds of what was sent."""
        return [kind for kind, _what in self.sent]

    def creates(self) -> list[ResponseRequest]:
        """Return the requests of the creates sent."""
        return [what for kind, what in self.sent if kind == "create"]

    async def _create_response(self, **request: Any) -> None:
        self._send("create", request)
        self.on_create(request)

    async def _create_item(self, *, item: Any) -> None:
        self._send("item", item)

    async def _delete_item(self, *, item_id: str) -> None:
        self._send("delete", item_id)

    def _send(self, kind: str, what: Any) -> None:
        if kind in self.failures:
            raise self.failures[kind]
        self.sent.append((kind, what))
