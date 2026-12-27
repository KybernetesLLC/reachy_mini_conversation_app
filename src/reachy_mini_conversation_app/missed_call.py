"""Speech capability: a promised lookup is made, and a slow one is covered by a spoken line.

The model sometimes says "Let me check." and calls no tool. Once in a person's turn, such a reply
is followed by the nudge: a reply of his own that reads a note to call the tool he meant. And when
a lookup does run, he speaks a filler, one short line, unless a reply to the person has sounded:
at once for a search, which is always slow, and after a moment for another lookup tool.

The guard also keeps which replies spoke, so that a tool that only gestures gets no reply of its
own after a reply that said what there was to say.

See: docs/formal/conversation/model.md
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections import deque
from collections.abc import Callable, Sequence

from reachy_companion.speech.speech_ports import ResponseRequest
from reachy_companion.speech.tool_calls import ToolNotification
from reachy_companion.speech.tool_registry import ToolRegistry

from reachy_mini_conversation_app.response_requests import (
    FILLER_TAG,
    nudge_request,
    out_of_band_request,
    tagged,
)
from reachy_mini_conversation_app.turn_marks import TurnMarks

logger = logging.getLogger(__name__)

LOOKUP_PROMISE = re.compile(
    r"\b(let me (check|look|find out|search)(?! at you)|let me see (what|if|whether)"
    r"|(looking|look) (it|that|this) up|i'?ll (check|find out|look (it|that|this) up))\b",
    re.IGNORECASE,
)
FILLER_LINES = (
    "Let me check.",
    "One moment.",
    "Let me look that up.",
    "Just a second.",
)
FILLER_AFTER_SECONDS = 1.0  # a lookup tool still running this long gets a filler
SPOKEN_KEPT = 64  # how many replies that spoke are remembered


class MissedCallGuard:
    """What this reply has said and called, and what this turn has been given for it."""

    def __init__(
        self,
        marks: TurnMarks,
        *,
        ask: Callable[[ResponseRequest], None],
        is_connected: Callable[[], bool],
        is_call_running: Callable[[str], bool],
        tools: Callable[[], ToolRegistry],
        choose_line: Callable[[Sequence[str]], str],
    ) -> None:
        """Start with no turn and no reply.

        Args:
            marks: The turn's times: no filler is spoken once a reply has sounded.
            ask: Queues a request for a response.
            is_connected: Whether a session is open.
            is_call_running: Whether a tool call, by its id, still runs.
            tools: Returns the registry of the tools the model is told.
            choose_line: Picks one of the filler lines.
        """
        self._marks = marks
        self._ask = ask
        self._is_connected = is_connected
        self._is_call_running = is_call_running
        self._tools = tools
        self._choose_line = choose_line
        # This response.
        self._said = ""
        self._has_called = False
        self._has_spoken = False
        # This person's turn: each is used at most once.
        self._is_nudged = False
        self._is_filled = False
        self._last_line: str | None = None
        self._filler_tasks: set[asyncio.Task[None]] = set()  # held, so none is collected early
        self._spoken_responses: deque[str] = deque(maxlen=SPOKEN_KEPT)

    @property
    def call_source(self) -> str:
        """Who asks for a tool call made now, for its report: the nudge, or the person's turn."""
        return "missed_call_guard" if self._is_nudged else "turn"

    def turn_heard(self) -> None:
        """Start a person's turn: it may have its own nudge and filler."""
        self._is_nudged = False
        self._is_filled = False

    # --- a response, from its created event to its done -------------------------------------

    def response_created(self) -> None:
        """Start a response that has said and called nothing."""
        self._said = ""
        self._has_called = False
        self._has_spoken = False

    def spoke(self) -> None:
        """Note that the response has words or sound."""
        self._has_spoken = True

    def said(self, transcript: str) -> None:
        """Add a transcript to what the response said."""
        self._said += " " + transcript

    def called_tool(self) -> None:
        """Note that the response called a tool."""
        self._has_called = True

    def response_done(self, response_id: str | None, *, was_cut: bool) -> None:
        """Remember a finished response that was heard.

        Args:
            response_id: The response's id.
            was_cut: Whether the reply gate cut it, so that nobody heard it.
        """
        if self._has_spoken and not was_cut and response_id is not None:
            self._spoken_responses.append(response_id)

    def nudge_if_missed(self, *, is_filler: bool, was_interrupted: bool) -> bool:
        """Ask for the nudge if the response promised a lookup and called nothing.

        Args:
            is_filler: Whether the response is a filler, whose promise is ours.
            was_interrupted: Whether the companion stopped it: nothing more is to be said.

        Returns:
            Whether the nudge was asked for.
        """
        if is_filler or was_interrupted:
            return False
        text = self._said.strip()
        if self._has_called or self._is_nudged or not LOOKUP_PROMISE.search(text):
            return False
        self._is_nudged = True
        logger.warning("missed tool call: %r", text)
        if not self._is_connected():
            return False
        self._ask(nudge_request())
        return True

    def only_gestured(self, call: ToolNotification) -> bool:
        """Return whether a finished call needs no reply: a gesture, after a reply that spoke."""
        return (
            self._tools().kind(call.tool_name) == "gesture"
            and call.error is None
            and call.turn_id in self._spoken_responses
        )

    # --- the filler -------------------------------------------------------------------------

    def tool_started(self, tool_name: str, call_id: str) -> None:
        """Speak a filler for a tool that has just started, if it is one that takes long.

        Args:
            tool_name: The tool's name.
            call_id: The call's id.
        """
        kind = self._tools().kind(tool_name)
        if kind == "search":
            self._speak_filler()
        elif kind == "lookup":
            task = asyncio.create_task(self._speak_filler_if_slow(call_id))
            self._filler_tasks.add(task)
            task.add_done_callback(self._filler_tasks.discard)

    async def _speak_filler_if_slow(self, call_id: str) -> None:
        """Speak a filler if the call still runs after FILLER_AFTER_SECONDS."""
        await asyncio.sleep(FILLER_AFTER_SECONDS)
        if self._is_call_running(call_id):
            self._speak_filler()

    def _speak_filler(self) -> None:
        """Ask for a short line in his voice: once a turn, and never after his own sound."""
        if self._is_filled or self._marks.has_sounded or not self._is_connected():
            return
        self._is_filled = True
        line = self._choose_line([other for other in FILLER_LINES if other != self._last_line])
        self._last_line = line
        self._ask(
            out_of_band_request(
                tagged(FILLER_TAG),
                ["audio"],
                f"Say exactly these words, briefly, and nothing else: {line}",
                [{"type": "input_text", "text": "(Say the line now.)"}],
            )
        )
