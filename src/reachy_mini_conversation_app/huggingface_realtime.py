import asyncio
import base64
import json
import logging
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Final, Literal

import httpx
import numpy as np
from huggingface_hub import get_token
from numpy.typing import NDArray
from openai import AsyncOpenAI
from openai.types.realtime import (
    AudioTranscriptionParam,
    RealtimeAudioConfigInputParam,
    RealtimeAudioConfigOutputParam,
    RealtimeAudioConfigParam,
    RealtimeFunctionToolParam,
    RealtimeSessionCreateRequestParam,
    RealtimeToolsConfigParam,
)
from openai.types.realtime.realtime_audio_input_turn_detection_param import ServerVad
from reachy_companion.base.told_part import CHARS_PER_TOKEN
from reachy_companion.speech.leaked_markup import leakable_names
from reachy_companion.speech.notes import Thought
from reachy_companion.speech.service_events import ServiceEvents
from reachy_companion.speech.speech_ports import SpeechPorts
from reachy_companion.speech.talk_parts import make_talk_parts
from reachy_companion.speech.tool_results import tool_report
from typing_extensions import TypedDict
from websockets.exceptions import ConnectionClosedError

from reachy_mini_conversation_app import wire_log
from reachy_mini_conversation_app.config import (
    HF_LOCAL_CONNECTION_MODE,
    config,
    get_available_voices,
    get_default_voice,
    get_hf_connection_selection,
    get_hf_direct_ws_url,
    parse_hf_realtime_url,
)
from reachy_mini_conversation_app.conversation_handler import (
    ConversationHandler,
    HandlerOutput,
)
from reachy_mini_conversation_app.prompts import (
    get_profile_instructions,
    get_session_voice,
    get_thought_instructions,
    read_session_block,
)
from reachy_mini_conversation_app.streaming import AdditionalOutputs, audio_to_int16, wait_for_item
from reachy_mini_conversation_app.tools.background_tool_manager import (
    BackgroundToolManager,
    ToolNotification,
)
from reachy_mini_conversation_app.tools.core_tools import (
    ToolDependencies,
    ToolSpec,
    get_tool_specs,
)

if TYPE_CHECKING:
    from openai.resources.realtime.realtime import AsyncRealtimeConnection


logger = logging.getLogger(__name__)


def to_realtime_tools_config(tool_specs: list[ToolSpec]) -> RealtimeToolsConfigParam:
    """Convert app tool specs to the OpenAI-compatible realtime session shape."""
    realtime_tools: RealtimeToolsConfigParam = []
    for spec in tool_specs:
        realtime_tools.append(
            RealtimeFunctionToolParam(
                type="function",
                name=spec["name"],
                description=spec["description"],
                parameters=spec["parameters"],
            )
        )
    return realtime_tools


class HFNativeRateAudioPCM(TypedDict):
    """Hugging Face extension for native-rate PCM audio."""

    type: Literal["audio/pcm"]
    rate: None


def _native_rate_audio_pcm() -> HFNativeRateAudioPCM:
    """Return the Hugging Face native-rate PCM config."""
    return {"type": "audio/pcm", "rate": None}


def _build_openai_compatible_client_from_realtime_url(
    realtime_url: str,
    bearer_token: str | None,
) -> tuple[AsyncOpenAI, dict[str, str]]:
    """Build an OpenAI-compatible realtime client from a direct websocket/base URL."""
    parsed = parse_hf_realtime_url(realtime_url)
    client = AsyncOpenAI(
        api_key=bearer_token or "DUMMY",
        base_url=parsed.base_url,
        websocket_base_url=parsed.websocket_base_url,
    )
    return client, parsed.connect_query


# Largest message the client accepts from the server (websockets' max_size); the
# default, 1 MiB, closed the session with 1009 on an echoed image (2026-10-16).
REALTIME_MAX_MESSAGE_BYTES = 16 * 2**20


def session_size(session: Any) -> str:
    """What a session.update sends, sized: instructions and tool definitions, with a rough
    token count (CHARS_PER_TOKEN characters a token). The owner,
    2026-10-20: leaks grew with the context.
    """
    instructions = str(session.get("instructions") or "")
    tools = list(session.get("tools") or [])
    tools_chars = len(json.dumps(tools, default=str))
    return (
        f"instructions {len(instructions)} chars, {len(tools)} tools {tools_chars} chars, "
        f"~{(len(instructions) + tools_chars) // CHARS_PER_TOKEN} tokens"
    )


# The tool-call-log brief (2026-10-11): one /rpc notification per finished (or
# refused) tool call -- console.py's _dispatch_tool_call sends it as
# "conversation.tool" -- so the supervisor can keep a durable record
# (events.jsonl, kind "tool") of which of the robot's tools actually get used.
# Logging only: nothing here changes a tool's own behaviour, result, or timing.
#
# While the supervisor (or no /rpc peer at all) is unreachable, reports pile up
# here instead of blocking a tool call; past this many, the oldest is dropped.
TOOL_REPORT_QUEUE_MAX: Final[int] = 100

class HuggingFaceRealtimeHandler(ConversationHandler):
    """Realtime stream handler for the Hugging Face OpenAI-compatible endpoint."""

    # When (time.monotonic, the host's) the instructions were last read for a new session: the
    # companion keeps any silent note that session's starting block already held (11-07).
    memory_read_at: float | None = None

    def __init__(
        self,
        deps: ToolDependencies,
        ports: SpeechPorts,
    ):
        """Initialize the handler."""
        super().__init__(ports)

        self.deps = deps

        self.client: AsyncOpenAI
        self.connection: AsyncRealtimeConnection | None = None
        self.output_queue: asyncio.Queue[tuple[int, NDArray[np.int16]] | AdditionalOutputs] = (
            asyncio.Queue()
        )

        self._realtime_connect_query: dict[str, str] = {}
        # The companion's parts as the console holds them (parts.py), for the writer.
        self.parts_source: Callable[[], Any] | None = None
        self.tool_manager = BackgroundToolManager(ports.tools)
        # Set by shutdown(), cleared when start_up begins: a close during the client's build
        # opens no session.
        self._closing_on_request = False
        self._talk = make_talk_parts(
            deps,
            ports,
            self.observers,
            connection=lambda: self.connection,
            connection_lost=self._connection_lost,
            emit=lambda item: self.output_queue.put_nowait(item),
            flush_player=self._flush_player,
            report_tool_call=self._report_tool_call,
            thought_instructions=lambda: get_thought_instructions(),
        )
        self._events = ServiceEvents(
            self._talk,
            self.tool_manager,
            deps,
            camera=ports.camera,
            observers=self.observers,
            connection=lambda: self.connection,
            emit=lambda item: self.output_queue.put_nowait(item),
            flush_player=self._flush_player,
        )
        # What the console calls that is a part's own method.
        self.type_text = self._talk.notes.type_text
        self.add_glance = self._talk.notes.add_glance
        self.end_user_turn = self._events.end_user_turn
        self.mark_reply_heard = self._events.mark_reply_heard
        # The tool-call-log brief: a capped, in-memory backlog of conversation.tool
        # reports, drained through console.py's /rpc dispatch (see set_tool_call_observer).
        self._tool_report_queue: deque[dict[str, Any]] = deque(maxlen=TOOL_REPORT_QUEUE_MAX)
        self._tool_reports_dropped = 0

    def _resolve_backend_voice(
        self,
        voice: str | None,
        *,
        source: str,
        fallback: str | None = None,
    ) -> str | None:
        """Return a backend-supported voice, optionally falling back when unsupported."""
        available_voices = get_available_voices()
        voice_value = (voice or "").strip()
        if not voice_value:
            return fallback

        voice_by_lowercase = {candidate.lower(): candidate for candidate in available_voices}
        normalized_voice = voice_by_lowercase.get(voice_value.lower())
        if normalized_voice is not None:
            return normalized_voice

        if voice:
            logger.warning(
                "Ignoring unsupported %s %r; expected one of %s",
                source,
                voice,
                available_voices,
            )
        return fallback

    def _get_session_config(self, tool_specs: list[ToolSpec]) -> RealtimeSessionCreateRequestParam:
        """Return the Hugging Face OpenAI-compatible session config."""
        self.memory_read_at = time.monotonic()  # taken before the read: never after it
        text, header = read_session_block()  # the whole block, naming the S it is cut at
        instructions = self._talk.writer.connect(
            self.memory_read_at, get_profile_instructions(), text, header, self._held_parts()
        )
        return RealtimeSessionCreateRequestParam(
            type="realtime",
            instructions=instructions,
            audio=RealtimeAudioConfigParam(
                input=RealtimeAudioConfigInputParam(
                    # The OpenAI SDK type only includes 24 kHz PCM, but the HF
                    # compatible server uses rate=None for native 16 kHz mode.
                    format=_native_rate_audio_pcm(),  # type: ignore[typeddict-item]
                    transcription=AudioTranscriptionParam(
                        model="gpt-4o-transcribe",
                        language=config.REALTIME_TRANSCRIPTION_LANGUAGE,
                    ),
                    turn_detection=ServerVad(type="server_vad", interrupt_response=True),
                ),
                output=RealtimeAudioConfigOutputParam(
                    format=_native_rate_audio_pcm(),  # type: ignore[typeddict-item]
                    voice=self.get_current_voice(),
                ),
            ),
            tools=to_realtime_tools_config(tool_specs),
            tool_choice="auto",
        )

    def is_connected(self) -> bool:
        """Return whether the realtime connection is open."""
        return self.connection is not None

    async def emit(self) -> HandlerOutput:
        """Return the next queued output, or None when there is none."""
        return await wait_for_item(self.output_queue)

    def get_current_voice(self) -> str:
        """Return the voice currently selected for this handler."""
        default_voice = get_default_voice()
        voice = get_session_voice(default=default_voice)
        return (
            self._resolve_backend_voice(voice, source="session voice", fallback=default_voice)
            or default_voice
        )

    async def start_up(self) -> None:
        """Run one realtime session; after a drop the console's loop reconnects, gate first.

        No retry here: one ran after our own close when the close frame never came, and
        opened a session with the gate closed (11-05, twice).
        """
        self._closing_on_request = False
        self.client = await self._build_realtime_client()
        if self._closing_on_request:
            logger.info("Realtime session closed on request while connecting; not connecting")
            return
        try:
            await self._run_realtime_session()
        except ConnectionClosedError as e:
            if self._closing_on_request:
                # Our own close, its close frame missing (11-05): not a backend failure.
                logger.info("Realtime session closed on request with no close frame: %s", e)
                return
            logger.warning("Realtime websocket closed unexpectedly: %s", e)
            raise
        finally:
            # never keep a stale reference
            self.connection = None

    async def request_reply(self) -> bool:
        """Ask for a reply in-band, after a companion note (speaking first at a silence): only
        while no response is active or queued and nobody has started speaking; otherwise the
        moment has passed and nothing is asked. True when it was asked.
        """
        return self._talk.queue.ask_unless_busy(
            is_user_speaking=self._talk.notes.is_person_speaking
        )

    def drop_waiting_replies(self) -> int:
        """Drop the replies asked for and not yet sent; return how many there were."""
        return self._talk.queue.drop_waiting()

    def _connection_lost(self) -> None:
        """Forget the connection a send found closed, and the replies being made on it."""
        self.connection = None
        self._talk.tracker.clear()

    def _flush_player(self) -> object:
        """Empty the sound waiting to play, and return what the app says of it (`clear_queue`)."""
        return self.clear_queue() if self.clear_queue else None

    def _report_dropped_tool(self, completed_tool: ToolNotification) -> None:
        """Report a result from a closed session as cancelled; nothing goes to the model."""
        payload = tool_report(completed_tool, is_connected=False)
        payload["status"] = "cancelled"
        self._report_tool_call(payload)

    def _report_tool_call(self, payload: dict[str, Any]) -> None:
        """Queue one tool-call report and flush it; never blocks or slows a tool call."""
        queue = self._tool_report_queue
        if len(queue) >= (queue.maxlen or TOOL_REPORT_QUEUE_MAX):
            self._tool_reports_dropped += 1
            logger.warning(
                "tool report queue full (%d); dropping the oldest (%d dropped so far)",
                queue.maxlen,
                self._tool_reports_dropped,
            )
        queue.append(payload)
        self._flush_tool_reports()

    def _flush_tool_reports(self) -> None:
        """Send queued reports oldest-first; stop at the first one not delivered.

        The observer (console.py's _dispatch_tool_call) returns whether a /rpc
        peer could receive it. A report is popped only once delivered, so a
        report is never sent twice, and a down supervisor's backlog is retried
        -- in order -- on the next tool call.
        """
        observer = self.observers.tool_call
        if observer is None:
            return
        while self._tool_report_queue:
            item = self._tool_report_queue[0]
            try:
                delivered = observer(item)
            except Exception:
                logger.debug("tool-call observer raised; will retry later", exc_info=True)
                return
            if not delivered:
                return
            self._tool_report_queue.popleft()

    async def say(self, text: str) -> None:
        """Have him say this in his own words (`Notes.say`)."""
        await self._talk.notes.say(text)

    async def cancel_response(self) -> None:
        """Stop the reply being made (`ServiceEvents.interrupt`)."""
        await self._events.interrupt()

    def _held_parts(self) -> dict[str, Any]:
        """Return the companion's parts as the console holds them (parts.py), or none."""
        source = self.parts_source
        record = source() if callable(source) else None
        return dict(getattr(record, "held", None) or {})

    def parts_changed(self, record: Any) -> None:
        """Pass the console's parts record to the writer; called on the handler's loop."""
        self._talk.writer.parts_changed(dict(getattr(record, "held", None) or {}))

    def want_instructions(self, why: str) -> None:
        """Ask the writer to send his instructions again; `why` is for the log."""
        self._talk.writer.want(why)

    def add_note(
        self, text: str, now: bool = False, item_id: str | None = None
    ) -> "asyncio.Task[bool]":
        """Start to add a companion note (`Notes.add`)."""
        return self._talk.notes.add(text, item_id, now=now)

    @property
    def note_drop_reason(self) -> str | None:
        """Why the last note was dropped, for the RPC's answer to a note that goes at once."""
        return self._talk.notes.drop_reason

    async def answer_thought(
        self,
        thought_id: str,
        sender: str,
        text: str,
        images: list[str],
        turns: list[tuple[str, str]],
    ) -> None:
        """Ask for a written reply to a thought (`Notes.think`)."""
        self._talk.notes.think(Thought(thought_id, sender, text, images, turns))

    async def _run_realtime_session(self) -> None:
        """Establish and manage a single realtime session."""
        tool_specs = get_tool_specs()
        logger.info(
            "Tools to be used in conversation: %s",
            [tool["name"] for tool in tool_specs],
        )
        self._talk.gate.session_opened(
            leakable_names([spec["name"] for spec in tool_specs], self.ports.tools())
        )
        connect_kwargs: dict[str, Any] = {}
        if self._realtime_connect_query:
            connect_kwargs["extra_query"] = self._realtime_connect_query
        # 2026-10-16: the server echoes image data URLs back in conversation.item.created;
        # the websockets default of 1 MiB closed the session with 1009. Upstream's value.
        # No permessage-deflate (the companion, 11-22): websockets offers it by default and the
        # server took it, so every 80 ms mic chunk, base64 text that barely compresses, went
        # through zlib: about 6% of a core on the Pi during talk, for a few bytes saved.
        connect_kwargs["websocket_connection_options"] = {
            "max_size": REALTIME_MAX_MESSAGE_BYTES,
            "compression": None,
        }
        # The companion's wire log (11-14): every send and receive recorded while the session runs;
        # the connection as is when the log is off (its path unset).
        async with (
            self.client.realtime.connect(**connect_kwargs) as raw_conn,
            wire_log.tap(
                raw_conn,
                backend_host=str(getattr(self.client, "base_url", "") or "") or None,
                profile=getattr(config, "REACHY_MINI_CUSTOM_PROFILE", None),
            ) as conn,
        ):
            try:
                session_config = self._get_session_config(tool_specs)
                await self._talk.writer.open(conn, session_config)  # its first write
                logger.info(
                    "Realtime session initialized with profile=%r voice=%r",
                    getattr(config, "REACHY_MINI_CUSTOM_PROFILE", None),
                    self.get_current_voice(),
                )
            except Exception:
                logger.exception("Realtime session.update failed; aborting startup")
                raise

            logger.info("Realtime session updated successfully")
            logger.info("Realtime session size: %s", session_size(session_config))

            # Manage events received from the realtime server.
            self.connection = conn
            self._talk.session_opened()
            self.observers.notify_session("started")  # the companion's turn pairing starts again

            response_sender_task: asyncio.Task[None] | None = None
            try:
                # Start the background tool manager
                self.tool_manager.start_up(
                    tool_callbacks=[self._talk.results.give],
                    dropped_callbacks=[self._report_dropped_tool],
                )

                # Start the response sender worker
                response_sender_task = asyncio.create_task(
                    self._talk.queue.send_waiting(), name="response-sender"
                )

                async for event in self.connection:
                    await self._events.handle(event)
            finally:
                self._talk.context.log_session(creates_sent=self._talk.queue.creates_sent)
                # Audio still held belongs to a response this session will not finish.
                self._talk.gate.session_closed()

                # Stop the response sender worker.
                if response_sender_task is not None:
                    response_sender_task.cancel()
                    try:
                        await response_sender_task
                    except asyncio.CancelledError:
                        pass

                # Stop background tool manager tasks (listener + cleanup) in all paths.
                await self.tool_manager.shutdown()

    # Microphone receive
    async def receive(self, frame: tuple[int, NDArray[np.int16]]) -> None:
        """Receive audio frame from the microphone and send it to the realtime server.

        Handles both mono and stereo audio formats, converting to the expected
        mono format for the realtime API.

        Args:
            frame: A tuple containing (sample_rate, audio_data).

        """
        if not self.connection:
            return

        _, audio_frame = frame
        if audio_frame.size == 0:
            return

        # Reshape if needed
        if audio_frame.ndim == 2:
            # channels-last convention
            if audio_frame.shape[1] > audio_frame.shape[0]:
                audio_frame = audio_frame.T
            # Multiple channels -> Mono channel
            if audio_frame.shape[1] > 1:
                audio_frame = audio_frame[:, 0]

        # Cast if needed
        audio_frame = audio_to_int16(audio_frame)

        # Send to the realtime input buffer (guard against races during reconnect).
        try:
            audio_message = base64.b64encode(audio_frame.tobytes()).decode("utf-8")
            await self.connection.input_audio_buffer.append(audio=audio_message)
        except Exception as e:
            logger.debug("Dropping audio frame: connection not ready (%s)", e)
            return

    async def shutdown(self) -> None:
        """Shutdown the handler."""
        # First, before any await: on the handler's loop the gate's clear and this are one step,
        # so a start_up that has not connected yet sees it (AppSession.tla, the companion).
        self._closing_on_request = True
        # A session that closes between speech_started and speech_stopped never hears the
        # stop: release the listening pose here, or breathing (and every idle body turn,
        # which waits for it) stays off with no session open (the companion, 2026-10-19).
        await self.end_user_turn()
        # Unblock the response sender worker so it can exit
        self._talk.tracker.clear()

        # Stop background tool manager tasks (listener + cleanup)
        await self.tool_manager.shutdown()

        if self.connection:
            try:
                await self.connection.close()
            except ConnectionClosedError as e:
                logger.debug(f"Connection already closed during shutdown: {e}")
            except Exception as e:
                logger.debug(f"connection.close() ignored: {e}")
            finally:
                self.connection = None

        # Clear any remaining items in the output queue
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def _build_realtime_client(self) -> AsyncOpenAI:
        """Build the Hugging Face OpenAI-compatible realtime client."""
        configured_bearer_token = (config.HF_TOKEN or "").strip()
        connection_selection = get_hf_connection_selection()
        direct_realtime_url = get_hf_direct_ws_url()
        if connection_selection.mode == HF_LOCAL_CONNECTION_MODE:
            if not direct_realtime_url:
                raise RuntimeError(
                    "HF_REALTIME_WS_URL must be set when HF_REALTIME_CONNECTION_MODE=local"
                )
            client, connect_query = _build_openai_compatible_client_from_realtime_url(
                direct_realtime_url,
                configured_bearer_token,
            )
            self._realtime_connect_query = connect_query
            logger.info("Using direct Hugging Face realtime endpoint %s", direct_realtime_url)
            return client

        session_url = connection_selection.session_url
        if not session_url:
            raise RuntimeError("Built-in Hugging Face session proxy URL is unavailable")
        if direct_realtime_url:
            logger.info("HF_REALTIME_CONNECTION_MODE=deployed; ignoring HF_REALTIME_WS_URL.")

        bearer_token = configured_bearer_token or (get_token() or "").strip()
        allocator_headers = {"User-Agent": "reachy-mini-conversation-app"}
        if bearer_token:
            allocator_headers["X-Reachy-Mini-Authorization"] = f"Bearer {bearer_token}"
        allocator_payload: dict[str, str] = {}
        try:
            hardware_id = self.deps.reachy_mini.client.get_status(wait=False).hardware_id
        except (AssertionError, ConnectionError, TimeoutError) as e:
            logger.warning("Daemon status unavailable for realtime session allocation: %s", e)
        else:
            if hardware_id:
                allocator_payload["hardware_id"] = hardware_id

        async with httpx.AsyncClient(timeout=10.0) as http_client:
            response = await http_client.post(
                session_url, headers=allocator_headers, json=allocator_payload
            )
            response.raise_for_status()
            payload = response.json()

        connect_url = payload.get("connect_url")
        if not isinstance(connect_url, str) or not connect_url:
            raise RuntimeError(
                f"Session allocator response did not contain a valid connect_url: {payload!r}"
            )

        parsed_connect_url = parse_hf_realtime_url(connect_url)
        if not parsed_connect_url.has_realtime_path:
            raise ValueError(
                f"Expected realtime connect URL ending with /realtime, got: {connect_url}"
            )

        logger.info("Allocated realtime session %s", payload.get("session_id") or "<unknown>")
        client, connect_query = _build_openai_compatible_client_from_realtime_url(
            connect_url,
            bearer_token,
        )
        self._realtime_connect_query = connect_query
        return client
