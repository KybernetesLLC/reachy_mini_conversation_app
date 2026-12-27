"""Speech capability: what is done about markup that a reply carries in its words.

The model sometimes writes a tool call, or speech tags, into his words. The reply gate
(`reply_gate`) decides whether such a reply is heard. This module does the rest:

- a leaked call is logged and reported. If the gate cut it, its tool runs here when it is leak
  safe, and a leaked `express` runs with the arguments written in the reply;
- the reply is taken out of the talk, because the model copies its own recent replies and one kept
  leak brings the next;
- tags around spoken words are counted, and once a session the model is told to stop;
- markup of a shape the gate does not know raises a warning.

A leaked call has no id at the service, so nothing about it is sent back there.

See: docs/formal/conversation/model.md
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable, Collection, Coroutine
from typing import Any, Protocol

from reachy_companion.speech.leaked_express import leaked_express
from reachy_companion.speech.spoken_check import (
    CUT_AND_EXECUTE,
    ToolNames,
    Verdict,
    without_ssml,
)
from reachy_companion.speech.talk_prune import TalkPrune
from reachy_companion.speech.tool import Tool, ToolArguments, ToolDependencies
from reachy_companion.speech.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)

# Tools no longer on the list, whose names the model still writes from habit: cut, never run.
RETIRED_LEAK_SAFE = ("idle_do_nothing",)

# Markup of no known shape: an angle tag of a plain name, or a call wrapper's name.
UNKNOWN_MARKUP = re.compile(
    r"<\s*/?\s*([A-Za-z_]{3,20})\s*/?\s*>|\b(tool_code|tool_call|function_call)\b", re.IGNORECASE
)

TAGS_NOTE = (
    "Your last reply was wrapped in markup such as <speak>...</speak>, and your voice read "
    "the tags aloud as words. Write plain spoken words only, never tags."
)


class _Items(Protocol):
    """The realtime connection's `conversation.item`."""

    async def delete(self, *, item_id: str) -> object:
        """Delete an item of the talk."""


class _Conversation(Protocol):
    """The realtime connection's `conversation`."""

    @property
    def item(self) -> _Items:
        """What deletes its items."""


class ScrubConnection(Protocol):
    """A realtime connection, as far as the scrub uses it."""

    @property
    def conversation(self) -> _Conversation:
        """The talk."""


def leakable_names(told: Collection[str], registry: ToolRegistry) -> ToolNames:
    """Return the tool names a reply may leak: those the model is told, and the retired ones.

    Args:
        told: The names of the tools the session is told.
        registry: The tools, each of which says whether it is leak safe.
    """
    names = []
    for name in told:
        tool = registry.get(name)
        names.append((name, tool is not None and tool.leak_safe))
    retired = [(name, True) for name in RETIRED_LEAK_SAFE if name not in told]
    return ToolNames(names + retired)


class LeakedMarkup:
    """The acts that follow a leak, and the leaked calls still running."""

    def __init__(
        self,
        deps: ToolDependencies,
        prune: TalkPrune,
        *,
        tools: Callable[[], ToolRegistry],
        connection: Callable[[], ScrubConnection | None],
        report: Callable[[dict[str, Any]], None],
        add_note: Callable[[str], object],
    ) -> None:
        """Start with no call running and no tag counted.

        Args:
            deps: What the app hands to every tool.
            prune: The ledger of the talk's items, which a scrubbed reply leaves.
            tools: Returns the registry of the tools the model is told.
            connection: Returns the realtime connection, or None while there is none.
            report: Takes one tool call's report.
            add_note: Tells the model something, unspoken, at the next quiet moment.
        """
        self._deps = deps
        self._prune = prune
        self._tools = tools
        self._connection = connection
        self._report = report
        self._add_note = add_note
        self._running: set[asyncio.Task[None]] = set()  # held, so none is collected early
        self._tagged_replies = 0
        self._noted_connection: ScrubConnection | None = None  # the session told of its tags
        self._is_any_noted = False

    # --- a leaked call ----------------------------------------------------------------------

    def call_heard(self, call: Verdict) -> None:
        """Report a leaked call that was spoken: it is never run."""
        name = call.tool or ""
        logger.warning("possible leaked tool call: %s (%s) played", name, call.shape)
        self._report(self._call_report(name, "played"))

    def call_cut(self, call: Verdict) -> None:
        """Report a leaked call that the gate cut, and run it if its tool is leak safe."""
        name = call.tool or ""
        runs = call.action == CUT_AND_EXECUTE
        logger.warning("leaked tool call: %s (%s) cut; executed=%s", name, call.shape, runs)
        if runs:
            self._start(self._run_leak_safe(name))
        else:
            self._report(self._call_report(name, "cut"))

    def _start(self, run: Coroutine[Any, Any, None]) -> None:
        """Run a leaked call as a task of its own."""
        task = asyncio.create_task(run)
        self._running.add(task)
        task.add_done_callback(self._running.discard)

    async def _run_leak_safe(self, name: str) -> None:
        """Run a leak-safe tool with no arguments, and report how it went."""
        tool = self._tools().get(name)
        if tool is None and name in RETIRED_LEAK_SAFE:
            logger.debug("leaked tool call: %s is retired; cut, not run", name)
            return
        started = time.monotonic()
        status, failure = "ok", None
        try:
            if tool is None:
                raise LookupError(f"unknown tool: {name}")
            await tool(self._deps)
        except Exception as error:  # boundary: a tool's failure is reported, and ends nothing
            status, failure = "error", f"{type(error).__name__}: {error}"
            logger.warning("leaked tool call: %s failed: %s", name, failure)
            logger.debug("Where the leaked call failed", exc_info=True)
        self._report(self._call_report(name, status, started_at=started, failure=failure))

    def _run_express(self, said: str) -> None:
        """Run the `express` call written in a reply, if there is one, with its arguments."""
        arguments = leaked_express(said)
        tool = self._tools().get("express") if arguments else None
        if tool is not None and arguments:
            self._start(self._run_with(tool, arguments))

    async def _run_with(self, express: Tool, arguments: ToolArguments) -> None:
        """Run `express` with the arguments read from the reply, and report how it went."""
        started = time.monotonic()
        status, failure = "ok", None
        try:
            await express(self._deps, **arguments)
        except Exception as error:  # boundary: a tool's failure is reported, and ends nothing
            status, failure = "error", f"{type(error).__name__}: {error}"
            logger.warning("leaked express: failed: %s", failure)
            logger.debug("Where the leaked express failed", exc_info=True)
        logger.info("leaked express: run from the reply's text (%s)", status)
        self._report(self._call_report("express", status, started_at=started, failure=failure))

    def _call_report(
        self,
        name: str,
        status: str,
        *,
        started_at: float | None = None,
        failure: str | None = None,
    ) -> dict[str, Any]:
        """Return a leaked call's report, in the shape of a tool call's.

        Args:
            name: The tool's name.
            status: What became of the call.
            started_at: When it began to run (monotonic seconds), or None if it did not run.
            failure: What went wrong, if it did.
        """
        ran_ms = 0.0 if started_at is None else (time.monotonic() - started_at) * 1000
        return {
            "name": name,
            "args": {},
            "status": status,
            "error": failure,
            "ms": round(ran_ms, 1),
            "result_bytes": 0,
            "background": False,
            "session": self._connection() is not None,
            "source": "leaked",
            "turn_id": None,
        }

    # --- a reply's whole transcript ---------------------------------------------------------

    def without_tags(self, transcript: str) -> str:
        """Return a transcript without speech tags, whose names were read aloud.

        The first reply with tags in a session also gets the model a note, so that it stops
        copying its own tagged replies.
        """
        cleaned, tag_count = without_ssml(transcript)
        if not tag_count:
            return transcript
        self._tagged_replies += 1
        logger.warning(
            "SSML markup spoken in a reply: %d tag(s); %d tagged reply(s) so far",
            tag_count,
            self._tagged_replies,
        )
        connection = self._connection()
        if not self._is_any_noted or self._noted_connection is not connection:
            self._is_any_noted, self._noted_connection = True, connection
            self._add_note(TAGS_NOTE)
        return cleaned

    def act_on(self, said: str, *, is_marked: bool) -> None:
        """Run the `express` call a reply holds, or warn of markup the gate does not know.

        Args:
            said: The reply's whole transcript, without speech tags.
            is_marked: Whether the gate cut the reply or found a call in it.
        """
        if is_marked:
            self._run_express(said)
        else:
            self._warn_of_unknown(said)

    def _warn_of_unknown(self, said: str) -> None:
        """Warn of a spoken reply with markup of no known shape; only the tags' names are logged."""
        tags = sorted({found.group(1) or found.group(2) for found in UNKNOWN_MARKUP.finditer(said)})
        if not tags:
            return
        logger.warning("reply markup the gate does not know: %s", ", ".join(tags))
        self._report(self._call_report(tags[0], "unrecognised shape"))

    # --- the scrub --------------------------------------------------------------------------

    async def scrub(self, done_event: object) -> None:
        """Delete a leaked reply from the talk, by the ids its done event lists.

        It only deletes. The clean words are not put back: after a cut-in they would be words
        nobody heard. The caller awaits it before the reply's end is known, so the next create
        cannot go ahead of the deletes. The ids are logged, never the words.
        """
        connection = self._connection()
        if connection is None:
            return
        for item_id in _message_ids(done_event):
            try:
                await connection.conversation.item.delete(item_id=item_id)
                self._prune.forget(item_id)
                logger.info("leaked reply %s scrubbed from the talk", item_id)
            except Exception:  # boundary: one failed delete ends neither the rest nor the session
                logger.exception("leaked reply %s: not scrubbed", item_id)


def _message_ids(done_event: object) -> list[str]:
    """Return the ids of the messages that a done event's response made."""
    output = getattr(getattr(done_event, "response", None), "output", None) or []
    messages = [item for item in output if getattr(item, "type", None) == "message"]
    return [item_id for item in messages if (item_id := getattr(item, "id", None))]
