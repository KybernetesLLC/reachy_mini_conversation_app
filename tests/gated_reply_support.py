"""A reply given to the gate piece by piece, as the speech service's events come.

A test writes a reply as steps, for example `created(), words("Stay"), sound(1, 2), done()`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from reachy_companion.speech.speech_ports import AudioFrame
from reachy_companion.speech.talk_prune import TalkPrune
from speech_parts_support import (
    FakeConnection,
    FakeTool,
    frame,
    registry_of,
    settle,
    tool_dependencies,
)

from reachy_mini_conversation_app.leaked_markup import LeakedMarkup, leakable_names
from reachy_mini_conversation_app.reply_gate import ReplyGate

type Step = Callable[[GatedReply], Awaitable[None] | None]


class GatedReply:
    """A gate with its leaks, and what came out of them.

    Attributes:
        tools: The session's tools, by name.
        played: The samples of each piece of sound given to the player.
        flushes: How often the player was emptied.
        reports: The leaked calls reported: name, status and source.
        notes: What the model was told, unspoken.
    """

    def __init__(self) -> None:
        self.tools = {
            tool.name: tool
            for tool in (
                FakeTool("stay_quiet", leak_safe=True),
                FakeTool("web_search"),
                FakeTool("dance"),
                FakeTool("recall"),
                FakeTool("express"),
                FakeTool("music"),
            )
        }
        self.played: list[list[int]] = []
        self.flushes = 0
        self.reports: list[tuple[str, str, str]] = []
        self.notes: list[str] = []
        self.connection: FakeConnection | None = FakeConnection()
        self.prune = TalkPrune()
        registry = registry_of(*self.tools.values())
        self.leaks = LeakedMarkup(
            tool_dependencies(),
            self.prune,
            tools=registry,
            connection=lambda: self.connection,
            report=self._report,
            add_note=self.notes.append,
        )
        self.gate = ReplyGate(self.leaks, play=self._play, flush=self._flush)
        self.gate.session_opened(leakable_names(list(self.tools), registry()))

    def runs(self, name: str) -> int:
        """Return how often a tool ran."""
        return len(self.tools[name].runs)

    async def hear(self, *steps: Step) -> None:
        """Take the steps in order, then let the leaked calls run."""
        for step in steps:
            waited = step(self)
            if waited is not None:
                await waited
        await settle()

    def _play(self, played: AudioFrame) -> None:
        self.played.append([int(sample) for sample in played[1].reshape(-1)])

    def _flush(self) -> None:
        self.flushes += 1

    def _report(self, report: dict[str, Any]) -> None:
        self.reports.append((report["name"], report["status"], report["source"]))


def created() -> Step:
    """The service begins a response."""
    return lambda reply: reply.gate.response_created()


def words(text: str) -> Step:
    """The next words of its transcript."""
    return lambda reply: reply.gate.add_words(text)


def sound(*samples: int) -> Step:
    """The next piece of its sound."""
    return lambda reply: reply.gate.take_sound(frame(*samples))


def transcript(text: str) -> Step:
    """Its whole transcript."""
    return lambda reply: reply.gate.take_transcript(text)


def done() -> Step:
    """The service ends the response."""
    return lambda reply: reply.gate.response_done()


def cut_in() -> Step:
    """A person begins to speak, or the companion interrupts."""
    return lambda reply: reply.gate.drop_held()


def wait(seconds: float) -> Step:
    """Time passes."""
    return lambda _reply: asyncio.sleep(seconds)


def note_played(sizes: list[int]) -> Step:
    """Note how many pieces of sound the player has been given so far."""
    return lambda reply: sizes.append(len(reply.played))


def whole_reply(text: str, *, sound_first: bool) -> tuple[Step, ...]:
    """A reply with its transcript in one piece, before its sound or after it."""
    said, heard = (words(text),), (sound(1, 2), sound(3, 4))
    body = (*heard, *said) if sound_first else (*said, *heard)
    return (created(), *body, transcript(text), done())


def streamed_reply(*pieces: str) -> tuple[Step, ...]:
    """A reply whose transcript comes in pieces, with sound after each."""
    body = [
        step
        for number, piece in enumerate(pieces)
        for step in (words(piece), sound(number, number))
    ]
    return (created(), *body, transcript("".join(pieces)), done())
