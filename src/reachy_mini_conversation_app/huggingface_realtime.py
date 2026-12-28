import asyncio
import base64
import json
import logging
import random
import time
import uuid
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
from reachy_companion.speech.context_use import ContextUse
from reachy_companion.speech.leaked_markup import LeakedMarkup, leakable_names
from reachy_companion.speech.missed_call import MissedCallGuard
from reachy_companion.speech.notes import Notes, Thought
from reachy_companion.speech.reply_gate import ReplyGate
from reachy_companion.speech.reply_queue import ReplyQueue
from reachy_companion.speech.response_requests import (
    FILLER_TAG,
    NUDGE_TAG,
    THOUGHT_TAG,
    is_in_band,
    response_id,
    response_tag,
)
from reachy_companion.speech.response_tracker import ResponseTracker
from reachy_companion.speech.speech_ports import SpeechPorts
from reachy_companion.speech.tool_results import ToolResults, tool_report
from reachy_companion.speech.turn_marks import TurnMarks
from reachy_companion.speech.wire_log import mark
from typing_extensions import TypedDict
from websockets.exceptions import ConnectionClosedError

from reachy_mini_conversation_app import instructions_writer, talk_prune, wire_log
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
from reachy_mini_conversation_app.output_gate import (
    without_calls,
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
    ToolCallRoutine,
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

MID_REPLY_LEFT_S = 0.5  # a barge-in this far from his reply's end cut it mid-way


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

    SAMPLE_RATE = 16000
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
        self._prune = talk_prune.TalkPrune()
        # The only sender of his instructions. The parts it composes are the console's record
        # (parts.py), read through `parts_source`.
        self._writer = instructions_writer.InstructionsWriter(
            self._prune, connection=lambda: self.connection, on_sent=lambda: self._context.instructions_landed()
        )
        self.parts_source: Callable[[], Any] | None = None

        # Background tool manager
        self.tool_manager = BackgroundToolManager(ports.tools)

        # The two know each other: the queue waits for the tracker's responses, and the tracker
        # tells the queue of a turn that ended with its reply.
        self._tracker = ResponseTracker(
            self._writer, end_turn=lambda item: self._reply_queue.end_turn(item)
        )
        self._reply_queue = ReplyQueue(
            self._tracker,
            self._writer,
            connection=lambda: self.connection,
            give_up_thought=lambda thought_id: self._notes.give_up_thought(thought_id),
        )
        self._turn_marks = TurnMarks()
        self._context = ContextUse(
            self._writer,
            self._prune,
            tracker=self._tracker,
            marks=self._turn_marks,
            observers=self.observers,
            connection=lambda: self.connection,
        )
        # Set by shutdown(), cleared when start_up begins: a close during the client's build
        # opens no session.
        self._closing_on_request = False
        self._missed_calls = MissedCallGuard(
            self._turn_marks,
            ask=self._reply_queue.ask,
            is_connected=self.is_connected,
            is_call_running=lambda call_id: self._results.is_running(call_id),
            tools=ports.tools,
            choose_line=random.choice,
        )
        self._results = ToolResults(
            ports.tools,
            queue=self._reply_queue,
            tracker=self._tracker,
            marks=self._turn_marks,
            missed_calls=self._missed_calls,
            context=self._context,
            observers=self.observers,
            connection=lambda: self.connection,
            connection_lost=self._connection_lost,
            show=lambda line: self.output_queue.put_nowait(line),
            report=self._report_tool_call,
        )
        # The tool-call-log brief: a capped, in-memory backlog of conversation.tool
        # reports, drained through console.py's /rpc dispatch (see set_tool_call_observer).
        self._tool_report_queue: deque[dict[str, Any]] = deque(maxlen=TOOL_REPORT_QUEUE_MAX)
        self._tool_reports_dropped = 0
        self._leaks = LeakedMarkup(
            deps,
            self._prune,
            tools=ports.tools,
            connection=lambda: self.connection,
            report=self._report_tool_call,
            add_note=lambda text: self._notes.add(text),
        )
        self._gate = ReplyGate(
            self._leaks,
            play=lambda frame: self.output_queue.put_nowait(frame),
            flush=self._flush_player,
        )
        self._notes = Notes(
            self._reply_queue,
            self._tracker,
            gate=self._gate,
            context=self._context,
            observers=self.observers,
            thought_instructions=lambda: get_thought_instructions(),
            connection=lambda: self.connection,
        )
        # What the console calls that is a part's own method.
        self.type_text = self._notes.type_text
        self.add_glance = self._notes.add_glance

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
        instructions = self._writer.connect(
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
        return self._reply_queue.ask_unless_busy(is_user_speaking=self._notes.is_person_speaking)

    def drop_waiting_replies(self) -> int:
        """Drop the replies asked for and not yet sent; return how many there were."""
        return self._reply_queue.drop_waiting()

    def _connection_lost(self) -> None:
        """Forget the connection a send found closed, and the replies being made on it."""
        self.connection = None
        self._tracker.clear()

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
        await self._notes.say(text)

    async def end_user_turn(self) -> None:
        """End a half-heard user turn: the microphone was muted or stopped mid-utterance.

        No speech_stopped or transcript will come for the open item, so the turn ends here as
        at an empty end, and the listening pose is released.
        """
        self._notes.speech_lost()
        item = self._reply_queue.open_turn
        if await self._writer.at_empty_end(item, "the microphone stopped"):
            self._reply_queue.end_turn(item)
        try:
            self.deps.movement_manager.set_listening(False)
        except Exception:
            logger.debug("end_user_turn: could not release the listening pose", exc_info=True)
        # No input_audio_buffer.clear: the hosted backend answers it "Unknown or invalid
        # event" (2026-10-09, 11:22), and the muted microphone sends nothing more anyway.

    async def cancel_response(self) -> None:
        """Stop the reply still being generated: the companion interrupted it.

        conversation.interrupt (a reminder's stop) flushes the player; without this the
        rest of a reply still generating would stream in after the flush and play. Drops
        the audio the output gate holds, cancels the live response on the server, and
        drops every audio delta until the next response is created. The latest response's
        tools get no follow-up reply, done or not. With no response live there is nothing
        to cancel: a cancel then could only land on the next reply.
        """
        self._gate.drop_held()
        self._tracker.interrupt()
        # The turn is over: a camera picture still being taken for it is canceled and never sent
        # (the companion's unit 62b, Requests.tla NoSendAfterCancel). The tool answers no picture.
        self.ports.camera.cancel_grabs("the companion interrupted the reply")
        if self._tracker.is_idle or not self.connection:
            return
        self._tracker.drop_rest()
        try:
            await self.connection.response.cancel()
        except Exception as e:
            logger.debug("interrupt: could not cancel the live response (%s)", e)

    def _held_parts(self) -> dict[str, Any]:
        """Return the companion's parts as the console holds them (parts.py), or none."""
        source = self.parts_source
        record = source() if callable(source) else None
        return dict(getattr(record, "held", None) or {})

    def parts_changed(self, record: Any) -> None:
        """Pass the console's parts record to the writer; called on the handler's loop."""
        self._writer.parts_changed(dict(getattr(record, "held", None) or {}))

    def want_instructions(self, why: str) -> None:
        """Ask the writer to send his instructions again; `why` is for the log."""
        self._writer.want(why)

    def mark_reply_heard(self, first_push_at: float, heard_at: float) -> None:
        """Note in the wire log which response was first heard, and how long that took.

        Args:
            first_push_at: When the reply's audio was first pushed to the speaker, monotonic.
            heard_at: When the speaker's monitor first heard it, monotonic.

        """
        heard = self._turn_marks.take_heard(first_push_at, heard_at)
        if heard is None:
            return
        response_id, seconds = heard
        mark(
            self.connection,
            "reply.heard",
            response_id=response_id,
            after_first_audio_seconds=round(seconds, 3),
            push_to_sound_seconds=round(heard_at - first_push_at, 3),
        )

    def add_note(
        self, text: str, now: bool = False, item_id: str | None = None
    ) -> "asyncio.Task[bool]":
        """Start to add a companion note (`Notes.add`)."""
        return self._notes.add(text, item_id, now=now)

    @property
    def note_drop_reason(self) -> str | None:
        """Why the last note was dropped, for the RPC's answer to a note that goes at once."""
        return self._notes.drop_reason

    async def answer_thought(
        self,
        thought_id: str,
        sender: str,
        text: str,
        images: list[str],
        turns: list[tuple[str, str]],
    ) -> None:
        """Ask for a written reply to a thought (`Notes.think`)."""
        self._notes.think(Thought(thought_id, sender, text, images, turns))

    def _on_item_created(self, event: Any) -> None:
        """Record a conversation item the backend created: a tail to the writer, any other in the ledger.

        His replies and tool calls come only as response.output_item.added; the person's items
        and the fork's own come as conversation.item.created. The talk prune never holds a tail,
        so a trim never deletes one and the tail does not count toward TRIM_AT.
        """
        item = getattr(event, "item", None)
        item_id = getattr(item, "id", None)
        if instructions_writer.is_tail_item(item_id):
            self._writer.tail_created(item_id)
            return
        self._prune.seen(item)
        self._context.trim_if_full()

    async def _on_speech_started(self, event: Any) -> None:
        """Open the person's turn: stop his reply's playback, listen, and tell the writer."""
        self._notes.speech_started()
        self.observers.mark_activity("user_speech_started", getattr(event, "item_id", None))
        self._turn_marks.speech_started()
        self._gate.drop_held()
        cut = self._flush_player()
        if isinstance(cut, tuple) and cut[1] > 0.0:
            logger.info("barge-in: %.1f s of a %.1f s reply unplayed", cut[1], cut[0])
        left = cut[1] if isinstance(cut, tuple) else 0.0
        self.deps.movement_manager.set_listening(True)
        started = getattr(event, "item_id", None)
        # a reply cut mid-way goes on if the turn proves empty
        self._reply_queue.speech_started(started, is_reply_cut=left > MID_REPLY_LEFT_S)
        await self._writer.turn_started(started, self._turn_marks.heard_item)
        logger.debug("User speech started")

    async def _on_error(self, event: Any) -> None:
        """Handle the backend's error event: a rejected create, a refusal, or another error.

        A delete answered not found goes to the writer, which matches its own by the event id;
        it never answers a response.create, so it wakes no waiting sender.
        """
        err = getattr(event, "error", None)
        msg = getattr(err, "message", str(err) if err else "unknown error")
        code = getattr(err, "code", "") or getattr(err, "type", "")
        if code == "conversation_item_not_found":
            logger.info("Realtime: %s", msg)
            self._writer.tail_not_found(getattr(err, "event_id", None))
            return
        if code == "conversation_already_has_active_response":
            self._tracker.create_refused()
            logger.info(
                "response.create rejected; worker will retry after active response finishes"
            )
        else:
            self._tracker.error_came()
            if (
                "function call outputs are pending" in str(msg)
                and self._reply_queue.ask_after_refusal()
            ):
                logger.info("Realtime refusal [%s], reply in hand: %s", code, msg)
                return
            logger.error("Realtime error [%s]: %s (raw=%s)", code, msg, err)
        if code == "input_audio_buffer_commit_empty":
            self.deps.movement_manager.set_listening(False)
        # Only errors a person can act on are shown; a say's cancel that came late is not one.
        if code not in (
            "input_audio_buffer_commit_empty",
            "conversation_already_has_active_response",
        ) and "cancel" not in str(code):
            await self.output_queue.put(
                AdditionalOutputs({"role": "assistant", "content": f"[error] {msg}"})
            )

    async def _run_realtime_session(self) -> None:
        """Establish and manage a single realtime session."""
        tool_specs = get_tool_specs()
        logger.info(
            "Tools to be used in conversation: %s",
            [tool["name"] for tool in tool_specs],
        )
        self._gate.session_opened(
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
                await self._writer.open(conn, session_config)  # its first write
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
            self._prune.reset()  # the companion's context budget: this session's items
            # A drop mid-response never brought its response.done, and what was queued or cut
            # belongs to the session that ended. The companion's speaker says an announcement
            # again when it sees the gap, so a kept one would be voiced twice.
            self._tracker.clear()
            dropped = self._reply_queue.session_opened()
            if dropped:
                logger.info("Dropped %d queued response(s) from the last session.", dropped)
            self._notes.session_opened()
            # Session-state hygiene: the last session's batch is over. Its cancelled tools'
            # results are dropped by the tool manager, never handled here.
            self._results.session_opened()
            self._context.session_opened()
            self._turn_marks.session_opened()
            self.observers.notify_session("started")  # the companion's turn pairing starts again

            response_sender_task: asyncio.Task[None] | None = None
            try:
                # Start the background tool manager
                self.tool_manager.start_up(
                    tool_callbacks=[self._results.give],
                    dropped_callbacks=[self._report_dropped_tool],
                )

                # Start the response sender worker
                response_sender_task = asyncio.create_task(
                    self._reply_queue.send_waiting(), name="response-sender"
                )

                async for event in self.connection:
                    logger.debug("Realtime event: %s", event.type)
                    if event.type in (
                        "conversation.item.created",
                        "conversation.item.added",
                        "response.output_item.added",
                    ):
                        self._on_item_created(event)
                    if event.type == "conversation.item.deleted":
                        self._writer.tail_deleted(getattr(event, "item_id", None))
                    if event.type == "input_audio_buffer.speech_started":
                        await self._on_speech_started(event)

                    if event.type == "input_audio_buffer.speech_stopped":
                        self._notes.speech_stopped()
                        self.observers.mark_activity("user_speech_stopped", getattr(event, "item_id", None))
                        self.deps.movement_manager.set_listening(False)
                        logger.debug("User speech stopped - server will auto-commit with VAD")

                    if event.type == "response.output_audio.done":
                        logger.debug("response completed")

                    if event.type == "response.output_text.delta":
                        self._missed_calls.spoke()
                        self._notes.add_written(getattr(event, "delta", "") or "")
                        logger.debug("response text delta")

                    if event.type == "response.output_text.done":
                        self._notes.take_written(getattr(event, "text", None) or "")

                    if event.type == "response.created":
                        self._tracker.created(
                            response_id(event),
                            heard_item=self._turn_marks.heard_item,
                            in_band=is_in_band(event),
                        )
                        self._reply_queue.response_created(in_band=is_in_band(event))
                        self._tracker.mark_answer(  # before the created time below is marked
                            response_id(event),
                            is_follow_up=self._reply_queue.is_follow_up_live,
                            is_nudge=response_tag(event) == NUDGE_TAG,
                            is_first_since_transcript=self._turn_marks.awaits_response,
                        )
                        self._missed_calls.response_created()
                        self._gate.response_created()
                        self._notes.response_created()
                        thought = response_tag(event) == THOUGHT_TAG
                        self.observers.mark_activity("response_created")
                        if not thought and self._turn_marks.response_created():
                            self._notes.person_answered()
                        logger.info("Response created (active)")

                    if event.type == "response.done":
                        self._tracker.log_dropped_sound()
                        if is_in_band(event) and self._gate.is_marked:
                            await self._leaks.scrub(event)  # before a sender can wake
                        thought = response_tag(event) == THOUGHT_TAG
                        if thought:  # its note, too, goes before a sender can wake
                            self._notes.thought_done(getattr(event, "response", None))
                        # Doesn't mean the audio is done playing
                        await self._tracker.done(response_id(event), in_band=is_in_band(event))
                        if is_in_band(event):
                            self._reply_queue.in_band_done()
                        # Checked against the function call's response_id on the robot (2026-10-23).
                        logger.debug(
                            "Response done: id=%s",
                            response_id(event),
                        )
                        usage = getattr(getattr(event, "response", None), "usage", None)
                        self._context.log_usage(usage)
                        if not self._gate.has_sound and not thought:
                            # A reply with no audio (tool-only): the companion's say waits on
                            # a transcript, so it learns at once that none is coming.
                            self.observers.mark_activity("response_done_silent")
                        if is_in_band(event):
                            self._context.reply_ended(usage)
                        self._gate.response_done()
                        # Before the first await: a finished tool waits on this response's done.
                        self._missed_calls.response_done(
                            response_id(event), was_cut=self._gate.is_cut
                        )
                        self._missed_calls.nudge_if_missed(
                            is_filler=response_tag(event) == FILLER_TAG,
                            was_interrupted=self._tracker.was_interrupted(response_id(event)),
                        )

                    if event.type == "conversation.item.input_audio_transcription.delta":
                        self.observers.mark_activity("user_transcription_delta")

                    # A failed transcription has no completion. The companion pairs each user
                    # speech window with its item's completion, so it hears of this one too.
                    if event.type == "conversation.item.input_audio_transcription.failed":
                        self.observers.mark_activity(
                            "user_transcription_failed", getattr(event, "item_id", None)
                        )
                        # rule 9: the failed end withdraws the open item's line; rule 14: it ends
                        failed = getattr(event, "item_id", None)
                        await self._writer.at_empty_end(failed, "a failed end")
                        self._reply_queue.end_turn(failed)
                        logger.warning(
                            "User transcription failed for item %s",
                            getattr(event, "item_id", None),
                        )

                    # Handle completed transcription (user finished speaking)
                    if event.type == "conversation.item.input_audio_transcription.completed":
                        self.observers.mark_activity(
                            "user_transcription_completed",
                            getattr(event, "item_id", None),
                        )
                        raw_transcript = event.transcript or ""
                        transcript = raw_transcript.strip()
                        logger.debug("User transcript: %s", raw_transcript)
                        self.deps.movement_manager.set_listening(False)

                        ended = getattr(event, "item_id", None)
                        if not transcript:
                            logger.debug("Ignoring empty user transcript")
                            # Rule 9: the empty end withdraws the open item's line before the
                            # re-create below, which would read it; rule 14: the turn ends.
                            await self._writer.at_empty_end(ended, "an empty end")
                            self._reply_queue.end_turn(ended)
                            self._reply_queue.ask_for_cut_reply()
                            continue
                        # Rule 6: the item ends; no write, so his reply still reads its line
                        # and the reply's done withdraws it (rule 9). The turn stays open for
                        # rule 14 until that done.
                        self._writer.turn_ended(ended, text=True)
                        self._reply_queue.transcript_came()
                        self._prune.mark_heard(getattr(event, "item_id", None))

                        self._turn_marks.transcript_came(getattr(event, "item_id", None))
                        # L13: tools still running stay in flight, so their batch gets one
                        # follow-up; every call brings a result (cancelled ones too), and a
                        # new session clears the set.
                        self._results.turn_heard()
                        self._missed_calls.turn_heard()

                        await self.output_queue.put(
                            AdditionalOutputs({"role": "user", "content": transcript})
                        )
                        self.observers.emit_transcript(
                            "user",
                            transcript,
                            item_id=getattr(event, "item_id", None),
                        )
                        # after the transcript: the companion holds the turn before the report
                        self._context.trim_if_full()

                    # Handle assistant transcription
                    if event.type == "response.output_audio_transcript.delta":
                        if getattr(event, "delta", ""):
                            self._missed_calls.spoke()
                        self._gate.add_words(getattr(event, "delta", "") or "")

                    if event.type == "response.output_audio_transcript.done":
                        self.observers.mark_activity("assistant_transcript_done")
                        self._gate.take_transcript(event.transcript or "")
                        logger.debug(f"Assistant transcript: {event.transcript}")
                        await self.output_queue.put(
                            AdditionalOutputs({"role": "assistant", "content": event.transcript})
                        )
                        said = self._leaks.without_tags(event.transcript or "")
                        was_cut = self._gate.cut_kind is not None
                        kept = said if was_cut else without_calls(said, self._gate.names)
                        if kept or not said:
                            # rule 5: the item it answered, by this response's own id; after a
                            # barge-in the text is what was generated, not all of it played
                            self.observers.emit_transcript(
                                "assistant",
                                kept,
                                artifact=self._gate.cut_kind,
                                answers=self._tracker.answered_item(
                                    getattr(event, "response_id", None)
                                ),
                            )
                        else:  # played, but only markup: logged by the supervisor, never kept (the review)
                            self.observers.emit_transcript(
                                "assistant", said, artifact="leaked tool call"
                            )
                        self._leaks.act_on(said, is_marked=was_cut or kept != said)
                        self._missed_calls.said(event.transcript or "")

                    # Handle audio delta
                    if event.type == "response.output_audio.delta" and self._tracker.drops_sound():
                        continue  # the interrupted reply's rest: never played
                    if event.type == "response.output_audio.delta":
                        decoded_pcm_bytes = base64.b64decode(event.delta)
                        decoded_pcm = np.frombuffer(decoded_pcm_bytes, dtype=np.int16).reshape(
                            1, -1
                        )
                        self.observers.mark_activity("assistant_audio_delta")
                        self._missed_calls.spoke()
                        self._turn_marks.sound_came(getattr(event, "response_id", None))
                        self._gate.take_sound((self.SAMPLE_RATE, decoded_pcm))
                    # ---- tool-calling plumbing ----
                    if event.type == "response.function_call_arguments.done":
                        self.observers.mark_activity("tool_call_received")
                        tool_name = getattr(event, "name", None)
                        args_json_str = getattr(event, "arguments", None)
                        call_id: str = str(getattr(event, "call_id", uuid.uuid4()))

                        logger.info(
                            "Tool call received — tool_name=%r, call_id=%s, args=%s",
                            tool_name,
                            call_id,
                            args_json_str,
                        )

                        if not isinstance(tool_name, str) or not isinstance(args_json_str, str):
                            logger.error(
                                "Invalid tool call: tool_name=%s (type=%s), args=%s (type=%s), call_id=%s",
                                tool_name,
                                type(tool_name).__name__,
                                args_json_str,
                                type(args_json_str).__name__,
                                call_id,
                            )
                            continue

                        self._results.call_started(call_id)
                        self._missed_calls.called_tool()
                        background_tool = await self.tool_manager.start_tool(
                            call_id=call_id,
                            tool_call_routine=ToolCallRoutine(
                                tool_name=tool_name,
                                args_json_str=args_json_str,
                                deps=self.deps,
                            ),
                            source=self._missed_calls.call_source,
                            turn_id=getattr(event, "response_id", None),
                        )

                        await self.output_queue.put(
                            AdditionalOutputs(
                                {
                                    "role": "assistant",
                                    "content": f"🛠️ Used tool {tool_name} with args {args_json_str}. The tool is now running. Tool ID: {background_tool.tool_id}",
                                },
                            ),
                        )
                        logger.info(
                            "Started background tool: %s (id=%s, call_id=%s)",
                            tool_name,
                            background_tool.tool_id,
                            call_id,
                        )
                        self._missed_calls.tool_started(tool_name, call_id)

                    if event.type == "error":
                        await self._on_error(event)
            finally:
                self._context.log_session(creates_sent=self._reply_queue.creates_sent)
                # Audio still held belongs to a response this session will not finish.
                self._gate.session_closed()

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
        self._tracker.clear()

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
