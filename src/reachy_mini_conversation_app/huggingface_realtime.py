"""The speech handler as the app calls it. What it does is in the companion's `speech` package.

It holds the companion's `ServiceConnection`, and what only the app needs: the reports of tool calls
that wait for the link to the supervisor, and the companion's parts as the console keeps them.
"""

import logging
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Final

from reachy_companion.speech.connection import ServiceConnection
from reachy_companion.speech.notes import Thought
from reachy_companion.speech.speech_ports import SpeechPorts
from reachy_companion.speech.tool_results import tool_report

from reachy_mini_conversation_app import wire_log
from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.conversation_handler import (
    AudioFrame,
    ConversationHandler,
    HandlerOutput,
)
from reachy_mini_conversation_app.profile_store import reader
from reachy_mini_conversation_app.streaming import wait_for_item
from reachy_mini_conversation_app.tools.background_tool_manager import ToolNotification
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies

if TYPE_CHECKING:
    import asyncio

    from reachy_companion.speech.speech_ports import LiveConnection

logger = logging.getLogger(__name__)

# How many tool-call reports are kept while the supervisor cannot be reached.
TOOL_REPORT_QUEUE_MAX: Final[int] = 100


class HuggingFaceRealtimeHandler(ConversationHandler):
    """The app's one speech handler."""

    def __init__(self, deps: ToolDependencies, ports: SpeechPorts):
        """Make the companion's connection; nothing is opened."""
        super().__init__(ports)
        self.deps = deps
        # The companion's parts as the console holds them (parts.py).
        self.parts_source: Callable[[], Any] | None = None
        self._tool_report_queue: deque[dict[str, Any]] = deque(maxlen=TOOL_REPORT_QUEUE_MAX)
        self._tool_reports_dropped = 0
        self._service = ServiceConnection(
            deps,
            ports,
            self.observers,
            settings=config,
            profile=reader,
            held_parts=self._held_parts,
            record_in_wire_log=wire_log.tap,
            flush_player=lambda: self.clear_queue() if self.clear_queue else None,
            report_tool_call=self._report_tool_call,
            drop_tool_result=self._report_dropped_tool,
        )
        self.output_queue = self._service.output_queue
        self.tool_manager = self._service.tool_manager
        self.add_glance = self._service.talk.notes.add_glance

    @property
    def connection(self) -> "LiveConnection | None":
        """The connection with a session open on it, or None."""
        return self._service.live

    @property
    def memory_read_at(self) -> float | None:
        """When the block the session started with was read (`ServiceConnection`)."""
        return self._service.memory_read_at

    def is_connected(self) -> bool:
        """Return whether a session is open."""
        return self.connection is not None

    async def start_up(self) -> None:
        """Run one session (`ServiceConnection.run`)."""
        await self._service.run()

    async def shutdown(self) -> None:
        """Close the session (`ServiceConnection.close`)."""
        await self._service.close()

    async def receive(self, frame: AudioFrame) -> None:
        """Send a frame from the microphone."""
        await self._service.send_audio(frame)

    async def emit(self) -> HandlerOutput:
        """Return the next queued output, or None when there is none."""
        return await wait_for_item(self.output_queue)

    async def say(self, text: str) -> None:
        """Have him say this in his own words (`Notes.say`)."""
        await self._service.talk.notes.say(text)

    async def type_text(self, text: str) -> None:
        """Take a typed line as the person's own words (`Notes.type_text`)."""
        await self._service.talk.notes.type_text(text)

    async def end_user_turn(self) -> None:
        """End a turn half heard (`ServiceEvents.end_user_turn`)."""
        await self._service.events.end_user_turn()

    def mark_reply_heard(self, first_push_at: float, heard_at: float) -> None:
        """Note which reply was first heard (`ServiceEvents.mark_reply_heard`)."""
        self._service.events.mark_reply_heard(first_push_at, heard_at)

    async def cancel_response(self) -> None:
        """Stop the reply being made (`ServiceEvents.interrupt`)."""
        await self._service.events.interrupt()

    async def request_reply(self) -> bool:
        """Ask for a reply after a note, unless someone speaks; return whether it was asked."""
        talk = self._service.talk
        return talk.queue.ask_unless_busy(is_user_speaking=talk.notes.is_person_speaking)

    def drop_waiting_replies(self) -> int:
        """Drop the replies asked for and not yet sent; return how many there were."""
        return self._service.talk.queue.drop_waiting()

    def add_note(
        self, text: str, now: bool = False, item_id: str | None = None
    ) -> "asyncio.Task[bool]":
        """Start to add a companion note (`Notes.add`)."""
        return self._service.talk.notes.add(text, item_id, now=now)

    @property
    def note_drop_reason(self) -> str | None:
        """Why the last note was dropped, for the RPC's answer to a note that goes at once."""
        return self._service.talk.notes.drop_reason

    async def answer_thought(
        self,
        thought_id: str,
        sender: str,
        text: str,
        images: list[str],
        turns: list[tuple[str, str]],
    ) -> None:
        """Ask for a written reply to a thought (`Notes.think`)."""
        self._service.talk.notes.think(Thought(thought_id, sender, text, images, turns))

    # --- the companion's parts, as the console keeps them ---------------------------------------

    def _held_parts(self) -> dict[str, Any]:
        """Return the companion's parts as the console holds them (parts.py), or none."""
        source = self.parts_source
        record = source() if callable(source) else None
        return dict(getattr(record, "held", None) or {})

    def parts_changed(self, record: Any) -> None:
        """Pass the console's parts record to the writer; called on the handler's loop."""
        self._service.talk.writer.parts_changed(dict(getattr(record, "held", None) or {}))

    def want_instructions(self, why: str) -> None:
        """Ask the writer to send his instructions again; `why` is for the log."""
        self._service.talk.writer.want(why)

    # --- the reports of tool calls --------------------------------------------------------------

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
