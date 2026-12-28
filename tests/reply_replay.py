"""Plays a scripted talk through the real speech handler, and records everything it does.

A test writes a talk as events of the speech service and calls of the console, on a clock that
only the script moves. The recording holds every message sent to the service, every item put on
the output queue, every report to an observer and every log line, each with its time. Two versions
of the handler that make the same recording do the same thing, in the same order.

The talks are invented: no household's words are in them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import selectors
import time
import types
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
from reachy_companion.speech import tool_calls
from reachy_companion.speech.audio_frames import AdditionalOutputs
from reachy_companion.speech.speech_ports import SpeechPorts
from reachy_companion.speech.tool import Tool, ToolDependencies
from reachy_companion.speech.tool_registry import ToolRegistry
from websockets.exceptions import ConnectionClosedError

import reachy_mini_conversation_app.huggingface_realtime as handler_module

START_SECONDS = 1000.0  # what the clock reads when a talk begins
SETTLE_SECONDS = 0.001  # long enough for every task that can run to run
PICTURE = "cGljdHVyZQ=="


class TalkStuckError(RuntimeError):
    """Every task waits, and no timer is set: the talk can never go on."""


class _InstantSelector(selectors.DefaultSelector):
    """A selector that moves the loop's clock to the next timer in place of waiting for it."""

    def __init__(self) -> None:
        super().__init__()
        self.now_seconds = START_SECONDS

    def select(self, timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
        ready = super().select(0)
        if ready:
            return ready
        if timeout is None:
            raise TalkStuckError
        self.now_seconds += max(0.0, timeout)
        return ready


class TalkLoop(asyncio.SelectorEventLoop):
    """An event loop whose time passes only while every task waits."""

    def __init__(self) -> None:
        self.selector = _InstantSelector()
        super().__init__(self.selector)

    def time(self) -> float:
        """Return the talk's clock, in seconds."""
        return self.selector.now_seconds


class ServiceEvent:
    """An event from the speech service: its type, and the fields that type has."""

    def __init__(self, event_type: str, **fields: Any) -> None:
        self.type = event_type
        self.__dict__.update(fields)

    def __repr__(self) -> str:
        """Return the same text in every run: a log line can hold an event."""
        fields = {key: value for key, value in vars(self).items() if key != "type"}
        return f"{self.type}({fields})"


class Fields(types.SimpleNamespace):
    """An object inside an event, such as its response or its error."""


class Recording:
    """What the handler did, one JSON line for each thing, in order."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, kind: str, *what: object) -> None:
        """Record one thing the handler did, at the clock's time."""
        since_start = round(time.monotonic() - START_SECONDS, 4)
        self.lines.append(json.dumps([since_start, kind, *what], default=repr, ensure_ascii=False))

    def of(self, kind: str) -> list[list[Any]]:
        """Return what was recorded of one kind, without its time and its kind."""
        found = [json.loads(line) for line in self.lines]
        return [entry[2:] for entry in found if entry[1] == kind]


class _LogRecorder(logging.Handler):
    """Puts the log lines in the recording: each one's level and text, not the logger's name."""

    def __init__(self, recording: Recording) -> None:
        super().__init__(logging.DEBUG)
        self._recording = recording

    def emit(self, record: logging.LogRecord) -> None:
        # A "Where ..." line only says where an error came from, which the line before it named.
        if record.name == "asyncio" or record.getMessage().startswith("Where the "):
            return
        error = record.exc_info[0] if record.exc_info else None
        raised = error.__name__ if error is not None else None
        self._recording.add("log", record.levelname, record.getMessage(), raised)


class ReplayConnection:
    """The service's end of one session: a script feeds it events, and it records each send.

    Attributes:
        open_seconds: How long the connect takes.
        send_seconds: How long a send takes; None for one that does not wait at all.
        is_lost: Whether every send now fails, as on a closed websocket.
        answers_close: Whether the service answers a close with a close frame of its own.
        on_create: Called with each response.create sent, so a script can answer it.
    """

    def __init__(
        self,
        recording: Recording,
        *,
        open_seconds: float,
        send_seconds: float | None,
        on_create: Callable[[dict[str, Any]], None],
    ) -> None:
        self._recording = recording
        self._events: asyncio.Queue[ServiceEvent | Exception | None] = asyncio.Queue()
        self.open_seconds = open_seconds
        self.send_seconds = send_seconds
        self.is_lost = False
        self.answers_close = True
        self.on_create = on_create
        self.session = Fields(update=self._sender("session.update"))
        self.conversation = Fields(
            item=Fields(
                create=self._sender("conversation.item.create"),
                delete=self._sender("conversation.item.delete"),
            )
        )
        self.input_audio_buffer = Fields(append=self._sender("input_audio_buffer.append"))
        self.response = Fields(
            create=self._sender("response.create"), cancel=self._sender("response.cancel")
        )

    def _sender(self, name: str) -> Callable[..., Awaitable[None]]:
        """Return the call that sends one kind of message."""

        async def send(**message: Any) -> None:
            if self.send_seconds is not None:
                await asyncio.sleep(self.send_seconds)
            if self.is_lost:
                self._recording.add("send failed", name)
                raise ConnectionClosedError(None, None)
            self._recording.add("sent", name, message)
            if name == "response.create":
                self.on_create(message)

        return send

    def wire_mark(self, name: str, **facts: object) -> None:
        """Record a mark for the wire log."""
        self._recording.add("wire mark", name, facts)

    def feed(self, event: ServiceEvent | Exception | None) -> None:
        """Hand over the next event: an exception is raised to the handler, None ends the talk."""
        if event is None or isinstance(event, Exception):
            self.is_lost = True
        self._events.put_nowait(event)

    async def close(self) -> None:
        """Close the session, as the handler asks."""
        self._recording.add("sent", "close")
        self.feed(None if self.answers_close else ConnectionClosedError(None, None))

    async def __aenter__(self) -> ReplayConnection:
        await asyncio.sleep(self.open_seconds)
        return self

    async def __aexit__(self, *_error: object) -> None:
        self._recording.add("connection left")
        self.is_lost = True

    def __aiter__(self) -> ReplayConnection:
        return self

    async def __anext__(self) -> ServiceEvent:
        event = await self._events.get()
        if event is None:
            raise StopAsyncIteration
        if isinstance(event, Exception):
            raise event
        return event


class ScriptedTool(Tool):
    """A tool that takes a set time and returns a set result."""

    description = "A scripted tool."
    parameters_schema: dict[str, Any] = {"type": "object", "properties": {}}

    def __init__(
        self,
        name: str,
        *,
        kind: str | None = None,
        seconds: float = 0.0,
        result: dict[str, Any] | Exception | None = None,
        needs_response: bool = True,
        leak_safe: bool = False,
    ) -> None:
        self.name = name
        self.kind = kind  # type: ignore[misc,assignment]
        self.needs_response = needs_response  # type: ignore[misc]
        self.leak_safe = leak_safe  # type: ignore[misc]
        self.seconds = seconds
        self.result = {"ok": True} if result is None else result

    async def __call__(self, _deps: ToolDependencies, **_arguments: Any) -> dict[str, Any]:
        await asyncio.sleep(self.seconds)
        if isinstance(self.result, Exception):
            raise self.result
        return dict(self.result)


def scripted_tools() -> list[ScriptedTool]:
    """Return one tool of each kind the handler tells apart."""
    picture = {"b64_im": PICTURE, "image_width": 4, "image_height": 3, "pose": [0.0], "luma": 80.0}
    return [
        ScriptedTool("web_search", kind="search", seconds=3.0, result={"answer": "Blue."}),
        ScriptedTool("weather", kind="lookup", seconds=1.6, result={"sky": "clear"}),
        ScriptedTool("tide_times", kind="lookup", seconds=0.2, result={"high": "noon"}),
        ScriptedTool("express", kind="gesture", seconds=0.4),
        ScriptedTool("dance", kind="plain", seconds=0.0, result={"ok": False, "why": "resting"}),
        ScriptedTool("camera", kind="plain", seconds=0.3, result=picture),
        ScriptedTool("stay_quiet", kind="plain", needs_response=False, leak_safe=True),
        ScriptedTool("nap_now", leak_safe=True, result=ValueError("not now")),
        ScriptedTool("broken_tool", kind="plain", seconds=0.1, result=ValueError("no such thing")),
        ScriptedTool("slow_tool", kind="lookup", seconds=45.0, result={"ok": True}),
    ]


def _say_nothing(message: dict[str, Any]) -> None:
    """Leave a response.create without an answer."""
    del message


@dataclass
class Talk:
    """One scripted talk: the handler under test, and what a script does to it.

    Attributes:
        handler: The real speech handler.
        recording: What it did so far.
        send_seconds: How long each send to the service takes; None for no wait at all.
        build_seconds: How long the service takes to say where to connect.
        open_seconds: How long the next connect takes.
        refusal: What the next connect raises.
        listening_fails: Whether the body cannot be told that a person speaks.
        unplayed: What a flush of the player reports: the reply's seconds, and those not played.
        on_create: Called with each response.create sent.
        connection: The session now open, or the last one.
    """

    handler: Any
    recording: Recording
    send_seconds: float | None = None
    build_seconds: float = 0.0
    open_seconds: float = 0.0
    refusal: Exception | None = None
    listening_fails: bool = False
    unplayed: tuple[float, float] | None = None
    on_create: Callable[[dict[str, Any]], None] = _say_nothing
    connection: ReplayConnection = field(init=False)
    _sessions: list[asyncio.Task[None]] = field(default_factory=list)

    def connect(self, **_settings: object) -> ReplayConnection:
        """Open a session, as the service's client does for the handler."""
        if self.refusal is not None:
            refusal, self.refusal = self.refusal, None
            raise refusal
        self.connection = ReplayConnection(
            self.recording,
            open_seconds=self.open_seconds,
            send_seconds=self.send_seconds,
            on_create=lambda message: self.on_create(message),
        )
        return self.connection

    def begin_session(self) -> None:
        """Start a session, and do not wait for it."""
        self._sessions.append(asyncio.create_task(self._run_session()))

    async def open_session(self) -> None:
        """Start a session and wait until the handler has set it up."""
        self.begin_session()
        await self.wait(1.0)

    async def _run_session(self) -> None:
        try:
            await self.handler.start_up()
            self.recording.add("session over", None)
        except Exception as error:  # noqa: BLE001 whatever ends a session is recorded
            self.recording.add("session over", type(error).__name__)

    async def close_session(self) -> None:
        """Close the session as the console does."""
        await self.handler.shutdown()
        self.recording.add("dropped at close", self.handler.drop_waiting_replies())
        await self.settle()

    async def lose_session(self) -> None:
        """Lose the connection, with no close frame."""
        self.connection.feed(ConnectionClosedError(None, None))
        await self.settle()

    async def hear(self, event_type: str, **fields: Any) -> None:
        """Give the handler one event of the service, and let every task run."""
        self.connection.feed(ServiceEvent(event_type, **fields))
        await self.settle()

    async def settle(self) -> None:
        """Let every task that can run now run."""
        await asyncio.sleep(SETTLE_SECONDS)

    async def wait(self, seconds: float) -> None:
        """Let time pass."""
        await asyncio.sleep(seconds)

    async def finish(self) -> None:
        """End what still runs, so nothing is left for the next talk."""
        for task in self._sessions:
            task.cancel()
        await asyncio.gather(*self._sessions, return_exceptions=True)
        left = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        for task in left:
            task.cancel()
        await asyncio.gather(*left, return_exceptions=True)

    # --- the usual sequences of events ----------------------------------------------------------

    async def person_starts(self, item: str) -> None:
        """A person begins to speak."""
        await self.hear("input_audio_buffer.speech_started", item_id=item)

    async def person_said(self, item: str, text: str) -> None:
        """A person stops speaking, and their transcript arrives; an empty text is a false start."""
        await self.hear("input_audio_buffer.speech_stopped", item_id=item)
        await self.hear("conversation.item.created", item=user_item(item))
        await self.hear(
            "conversation.item.input_audio_transcription.completed", item_id=item, transcript=text
        )

    async def person_says(self, item: str, text: str) -> None:
        """A person speaks a whole turn."""
        await self.person_starts(item)
        await self.wait(1.2)
        await self.person_said(item, text)

    async def reply_starts(self, response: str, metadata: dict[str, str] | None = None) -> None:
        """The service says that it began a response."""
        await self.hear("response.created", response=Fields(id=response, metadata=metadata))

    async def reply_sounds(self, response: str, value: int = 1) -> None:
        """One piece of a reply's sound arrives; its value tells the pieces apart."""
        await self.hear("response.output_audio.delta", response_id=response, delta=sound(value))

    async def reply_words(self, response: str, text: str) -> None:
        """One piece of a reply's transcript arrives."""
        await self.hear("response.output_audio_transcript.delta", response_id=response, delta=text)

    async def reply_transcript(self, response: str, text: str) -> None:
        """A reply's whole transcript arrives."""
        await self.hear(
            "response.output_audio_transcript.done",
            response_id=response,
            item_id=f"said_{response}",
            transcript=text,
        )

    async def reply_ends(self, response: str, **fields: Any) -> None:
        """The service says that a response is over."""
        await self.hear("response.done", response=finished_response(response, **fields))

    async def reply(self, response: str, text: str, **ending: Any) -> None:
        """A whole spoken reply."""
        await self.reply_starts(response, ending.get("metadata"))
        await self.reply_words(response, text[: len(text) // 2])
        await self.reply_sounds(response, 1)
        await self.reply_words(response, text[len(text) // 2 :])
        await self.reply_sounds(response, 2)
        await self.reply_transcript(response, text)
        await self.reply_ends(response, **ending)

    async def tool_call(self, response: str, tool: str, call: str, arguments: str = "{}") -> None:
        """A response calls a tool."""
        await self.hear(
            "response.function_call_arguments.done",
            response_id=response,
            name=tool,
            arguments=arguments,
            call_id=call,
        )

    async def refused(self, code: str, message: str) -> None:
        """The service answers with an error."""
        await self.hear(
            "error", error=Fields(code=code, message=message, type="error", event_id=None)
        )


def sound(value: int) -> str:
    """Return a piece of sound as the service sends it."""
    return {1: "AQABAA==", 2: "AgACAA==", 3: "AwADAA=="}[value]


def now_seconds() -> float:
    """Return the talk's clock."""
    return time.monotonic()


async def send_frame(talk: Talk, *samples: int, channels: int = 1) -> None:
    """Give the handler one frame from the microphone, as the console does."""
    await talk.handler.receive((16000, np.array([samples] * channels, dtype=np.int16).T))


async def glance(talk: Talk, *, picture_seconds: float = 0.0, at_open: bool = False) -> None:
    """Take a picture and add it to the talk, as the console does."""
    session = talk.handler.connection
    if session is None:
        talk.recording.add("glanced", None)
        return
    await talk.wait(picture_seconds)
    added = await send_glance(talk.handler, session, at_open=at_open)
    talk.recording.add("glanced", added)


def user_item(item: str) -> Fields:
    """Return the item that a person's turn makes in the talk."""
    return Fields(id=item, type="message", role="user")


def finished_response(
    response: str,
    *,
    metadata: dict[str, str] | None = None,
    status: str = "completed",
    reason: str | None = None,
    tokens: int | None = 2000,
    text: str | None = None,
) -> Fields:
    """Return the response that a response.done carries.

    Args:
        response: Its id.
        metadata: Its tag, for one asked for outside the conversation or for the nudge.
        status: How it ended.
        reason: Why it ended so.
        tokens: The input it read, in tokens; None when the service does not say.
        text: What it wrote, for a written reply.
    """
    parts = [] if text is None else [Fields(type="output_text", text=text)]
    return Fields(
        id=response,
        metadata=metadata,
        status=status,
        status_details=Fields(reason=reason),
        usage=(
            None
            if tokens is None
            else Fields(input_tokens=tokens, output_tokens=20, input_token_details=None)
        ),
        output=[Fields(id=f"said_{response}", type="message", content=parts)],
    )


def play(
    script: Callable[[Talk], Coroutine[Any, Any, None]],
    *,
    send_seconds: float | None = None,
    seed: int = 0,
) -> Recording:
    """Run a script against a new handler, on a clock of its own, and return the recording.

    Args:
        script: What happens in the talk.
        send_seconds: How long each send to the service takes; None for no wait at all.
        seed: Seeds the handler's own random choices.
    """
    loop = TalkLoop()
    recording = Recording()
    registry = ToolRegistry(scripted_tools())
    try:
        with _fixed_world(loop, recording, seed), _scripted_surroundings(registry):
            loop.run_until_complete(_play(script, recording, registry, send_seconds))
    finally:
        loop.close()
    return recording


async def _play(
    script: Callable[[Talk], Coroutine[Any, Any, None]],
    recording: Recording,
    registry: ToolRegistry,
    send_seconds: float | None,
) -> None:
    talk = _new_talk(recording, registry)
    talk.send_seconds = send_seconds
    try:
        await talk.open_session()
        await script(talk)
    finally:
        await talk.finish()


@contextmanager
def _fixed_world(loop: TalkLoop, recording: Recording, seed: int) -> Iterator[None]:
    """Fix the clock, the ids and the chances, and record every log line."""
    ids = iter(uuid.UUID(int=number << 96) for number in range(1, 1_000_000))
    root = logging.getLogger()
    recorder, level = _LogRecorder(recording), root.level
    root.addHandler(recorder)
    root.setLevel(logging.DEBUG)
    random.seed(seed)
    try:
        with (
            patch.object(time, "monotonic", loop.time),
            patch.object(time, "perf_counter", loop.time),
            patch.object(uuid, "uuid4", lambda: next(ids)),
            patch.object(random.SystemRandom, "choice", lambda _, lines: random.choice(lines)),
        ):
            yield
    finally:
        root.removeHandler(recorder)
        root.setLevel(level)


@contextmanager
def _scripted_surroundings(registry: ToolRegistry) -> Iterator[None]:
    """Give the handler scripted instructions and tools in place of the profile's."""
    record_of_call = tool_calls.BackgroundTool

    def start_on_the_talks_clock(**fields: Any) -> tool_calls.BackgroundTool:
        # The class took its own clock when it was defined, before this one was fixed.
        return record_of_call(started_at=time.monotonic(), **fields)

    with (
        patch.object(tool_calls, "BackgroundTool", start_on_the_talks_clock),
        patch.multiple(
            handler_module,
            get_profile_instructions=lambda: "You are a small robot.",
            get_thought_instructions=lambda: "Write back.",
            get_session_voice=lambda default: default,
            read_session_block=lambda: ("Earlier: a talk about the sea.", {}),
            get_tool_specs=registry.specs,
        ),
    ):
        yield


def _new_talk(recording: Recording, registry: ToolRegistry) -> Talk:
    """Build the real handler, with everything outside it recorded or scripted."""
    movement = MagicMock()
    ports = SpeechPorts(
        camera=Fields(cancel_grabs=lambda why: recording.add("grabs cancelled", why)),
        tools=lambda: registry,
    )
    handler = handler_module.HuggingFaceRealtimeHandler(
        ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement), ports
    )
    talk = Talk(handler, recording)

    def set_listening(on: bool) -> None:
        recording.add("listening pose", on)
        if talk.listening_fails:
            raise RuntimeError("no body")

    movement.set_listening = set_listening

    async def build_client(*_settings: object) -> Fields:
        await asyncio.sleep(talk.build_seconds)
        return Fields(realtime=Fields(connect=talk.connect), base_url="wss://service.invalid")

    _join(talk, build_client)
    _record_the_output(talk)
    return talk


# These functions, and `_scripted_surroundings`, are all that know the handler's own names.


async def send_glance(handler: Any, session: object, *, at_open: bool) -> bool:
    """Add a glance's picture if its session is still open; return whether it was added."""
    return await handler.add_glance(PICTURE, session=session, luma=120.0, is_at_open=at_open)


def _join(talk: Talk, build_client: Callable[..., Awaitable[Fields]]) -> None:
    """Give the handler the talk's clock and its service."""
    # Its default was bound before the clock was fixed.
    talk.handler._talk.writer.clock = time.monotonic
    talk.handler._build_realtime_client = build_client


def _record_the_output(talk: Talk) -> None:
    """Record what the handler queues for the player and the page, and what it reports."""
    handler, recording = talk.handler, talk.recording
    hold = handler.output_queue._put

    def put(item: object) -> None:
        if isinstance(item, AdditionalOutputs):
            recording.add("message", *item.args)
        else:
            rate, samples = item  # type: ignore[misc]
            recording.add("sound", rate, np.asarray(samples).tolist())
        hold(item)

    def flush() -> tuple[float, float] | None:
        recording.add("player flushed", talk.unplayed)
        return talk.unplayed

    def report(payload: dict[str, object]) -> bool:
        recording.add("tool report", payload)
        return True

    handler.output_queue._put = put
    handler.clear_queue = flush
    handler.set_activity_observer(lambda *a, **k: recording.add("activity", *a, k))
    handler.set_transcript_observer(lambda *a, **k: recording.add("transcript", *a, k))
    handler.set_session_observer(lambda *a, **k: recording.add("session", *a, k))
    handler.set_tool_call_observer(report)
    _observe_the_companions(
        handler,
        sight=lambda *a: recording.add("sight", *a),
        thought_reply=lambda *a: recording.add("thought reply", *a),
    )


def _observe_the_companions(handler: Any, **observers: Callable[..., None]) -> None:
    """Attach who hears of a picture added to the talk, and of a thought's reply."""
    handler.observers.sight = observers["sight"]
    handler.observers.thought_reply = observers["thought_reply"]
