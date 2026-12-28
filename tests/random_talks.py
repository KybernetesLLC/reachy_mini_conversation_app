"""Talks made of random events in a random order, to compare two versions of the speech handler.

`python random_talks.py COUNT OUTPUT` plays the talks of the seeds 0 to COUNT - 1 and writes what
the handler did in each. Two versions, each run with its own import path, must write the same
bytes. The events are the ones the handler tells apart, among them late events of an ended reply,
refusals, tool calls and their answers, a lost connection, and waits past each of its limits.
"""

from __future__ import annotations

import asyncio
import random
import sys
from collections.abc import Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from reachy_companion.base.told_part import Part
from websockets.exceptions import ConnectionClosedError

from reply_replay import (
    Fields,
    Recording,
    ServiceEvent,
    Talk,
    finished_response,
    glance,
    now_seconds,
    play,
    scripted_tools,
    send_frame,
    sound,
    user_item,
)

STEPS = (15, 60)
SEND_SECONDS = (None, None, 0.0, 0.01, 0.4)
# Just below and above each limit of the handler: the holds of the gate, the filler's wait, the
# retry of a refused request, and the longest wait for a reply's end.
WAITS_SECONDS = (
    0.0,
    0.01,
    0.15,
    0.29,
    0.31,
    0.49,
    0.6,
    0.99,
    1.1,
    1.51,
    3.0,
    12.0,
    29.9,
    30.1,
    45.0,
)
WORDS = (
    "It is a fine day.",
    "Let me look that up for you.",
    "I'll check.",
    "Dance",
    "Stay quiet.",
    "<stay_quiet/>",
    "<sta",
    "<nap_now/>",
    "Idle do nothing.",
    'express(feeling="joy")',
    '<tool_code>express(feeling="joy")</tool_code>',
    "Sure. <tool_code> express(",
    "(smiles)",
    "<speak>Hello.</speak>",
    "Well <blink> yes.",
    "Thinking Process: first",
    '[{"name": "weather", "arguments": {}}]',
    "",
)
ERRORS = (
    ("conversation_already_has_active_response", "active"),
    ("conversation_already_has_active_response", "active"),
    (
        "invalid_request_error",
        "Cannot create a response while function call outputs are pending",
    ),
    ("conversation_item_not_found", "no such item"),
    ("response_cancel_not_active", "nothing to cancel"),
    ("input_audio_buffer_commit_empty", "empty"),
    ("server_error", "try again"),
)


class SeededChance(random.Random):  # noqa: S311 a seeded order of events, not a secret
    """The chances of one talk: the same seed gives the same talk."""


def random_talk(seed: int) -> Recording:
    """Play the talk of one seed and return what the handler did."""
    chance = SeededChance(seed)
    return play(_Improviser(chance).run, send_seconds=chance.choice(SEND_SECONDS), seed=seed)


class _Improviser:
    """Chooses what happens next in one talk, with likely orders more often than unlikely ones."""

    def __init__(self, chance: random.Random) -> None:
        self.chance = chance
        self.talk: Talk
        self.items = 0
        self.replies: list[tuple[str, dict[str, str] | None]] = []  # begun, and not yet ended
        self.ended: list[tuple[str, dict[str, str] | None]] = []
        self.text = ""
        self.calls = 0
        self.thoughts = 0
        self.block_version = 0
        self.pictures: set[asyncio.Task[None]] = set()
        self.answers: set[asyncio.Task[None]] = set()
        self.answer_share = chance.choice((0.0, 0.5, 0.9, 1.0))
        self.settle_share = chance.choice((0.2, 0.7, 1.0))

    async def run(self, talk: Talk) -> None:
        """Do a random number of random things."""
        self.talk = talk
        talk.on_create = self._service_takes
        steps: dict[Callable[[], Awaitable[None]], int] = {
            self._wait: 14,
            self._person_starts: 6,
            self._person_ends: 9,
            self._whole_turn: 5,
            self._reply_starts: 6,
            self._reply_sounds: 9,
            self._reply_words: 9,
            self._reply_transcript: 5,
            self._reply_ends: 8,
            self._whole_reply: 6,
            self._tool_call: 8,
            self._error: 5,
            self._console_call: 9,
            self._late_event: 3,
            self._sends_fail: 1,
            self._session_change: 1,
            self._close_while_connecting: 1,
            self._event_fails: 1,
            self._microphone: 3,
            self._glance: 3,
            self._reply_heard: 3,
            self._block_comes: 2,
            self._many_turns: 1,
        }
        for _ in range(self.chance.randint(*STEPS)):
            step = self.chance.choices(list(steps), list(steps.values()))[0]
            await step()
        await talk.wait(self.chance.choice((0.0, 2.0, 70.0)))
        for task in (*self.answers, *self.pictures):
            task.cancel()

    # --- the service --------------------------------------------------------------------------

    async def _hear(self, event_type: str, **fields: Any) -> None:
        """Feed one event; the next may come before the handler has read it."""
        self.talk.connection.feed(ServiceEvent(event_type, **fields))
        if self.chance.random() < self.settle_share:
            await self.talk.settle()
        elif self.chance.random() < 0.5:
            await asyncio.sleep(0)

    def _service_takes(self, message: dict[str, Any]) -> None:
        """Answer a response.create, as the service does: begin it, refuse it, or say nothing."""
        if self.chance.random() >= self.answer_share:
            return
        metadata = (message.get("response") or {}).get("metadata")
        task = asyncio.create_task(self._answer(metadata))
        self.answers.add(task)
        task.add_done_callback(self.answers.discard)

    async def _answer(self, metadata: dict[str, str] | None) -> None:
        await asyncio.sleep(self.chance.choice((0.0, 0.002, 0.3, 1.0)))
        if self.chance.random() < 0.2:
            await self._error()
            return
        await self._begin(metadata)
        for step in (self._reply_words, self._reply_sounds, self._reply_transcript):
            if self.chance.random() < 0.7:
                await step()
        await asyncio.sleep(self.chance.choice((0.0, 0.05, 0.4)))
        if self.chance.random() < 0.8:
            await self._reply_ends()

    async def _begin(self, metadata: dict[str, str] | None) -> None:
        response = f"r{len(self.replies) + len(self.ended) + 1}"
        self.replies.append((response, metadata))
        self.text = ""
        await self._hear("response.created", response=Fields(id=response, metadata=metadata))

    async def _reply_starts(self) -> None:
        tags = (None, None, None, {"companion": "filler"}, {"companion": "nudge"})
        await self._begin(self.chance.choice(tags))

    def _current(self) -> tuple[str, dict[str, str] | None]:
        return self.replies[-1] if self.replies else ("r0", None)

    async def _reply_sounds(self) -> None:
        await self._hear(
            "response.output_audio.delta",
            response_id=self.chance.choice((self._current()[0], None)),
            delta=sound(self.chance.randint(1, 3)),
        )

    async def _reply_words(self) -> None:
        words = self.chance.choice(WORDS)
        cut = self.chance.randint(0, len(words))
        for piece in (words[:cut], words[cut:]):
            self.text += piece
            await self._hear(
                "response.output_audio_transcript.delta",
                response_id=self._current()[0],
                delta=piece,
            )

    async def _reply_transcript(self) -> None:
        text = self.text or self.chance.choice(WORDS)
        await self._hear(
            "response.output_audio_transcript.done",
            response_id=self._current()[0],
            item_id=f"said_{self._current()[0]}",
            transcript=text,
        )

    async def _reply_ends(self) -> None:
        if not self.replies:
            return
        response, metadata = self.replies.pop(self.chance.choice((-1, -1, -1, 0)))
        self.ended.append((response, metadata))
        status, reason = self.chance.choice(
            (
                ("completed", None),
                ("completed", None),
                ("cancelled", "turn_detected"),
                ("cancelled", None),
                ("failed", None),
            )
        )
        finished = finished_response(
            response,
            metadata=metadata,
            status=status,
            reason=reason,
            tokens=self.chance.choice((2000, 2100, 900, 4000, None)),
            text=self.chance.choice(WORDS),
        )
        await self._hear("response.done", response=finished)

    async def _whole_reply(self) -> None:
        await self._reply_starts()
        await self._reply_words()
        await self._reply_sounds()
        await self._reply_transcript()
        await self._reply_ends()

    async def _late_event(self) -> None:
        """Something of a reply that is over: its end again, or its sound."""
        if not self.ended:
            return
        response, metadata = self.chance.choice(self.ended)
        if self.chance.random() < 0.5:
            finished = finished_response(response, metadata=metadata)
            await self._hear("response.done", response=finished)
        else:
            await self._hear("response.output_audio.delta", response_id=response, delta=sound(3))

    async def _tool_call(self) -> None:
        tool = self.chance.choice(scripted_tools()).name
        for _ in range(self.chance.choice((1, 1, 2))):
            self.calls += 1
            await self._hear(
                "response.function_call_arguments.done",
                response_id=self.chance.choice((self._current()[0], self._current()[0], None)),
                name=tool,
                arguments="{}",
                call_id=f"c{self.calls}",
            )
        if self.chance.random() < 0.7:
            await self._reply_ends()

    async def _error(self) -> None:
        code, message = self.chance.choice(ERRORS)
        error = Fields(code=code, message=message, type="error", event_id=None)
        await self._hear("error", error=error)

    async def _wait(self) -> None:
        await self.talk.wait(self.chance.choice(WAITS_SECONDS))

    # --- the person ---------------------------------------------------------------------------

    async def _person_starts(self) -> None:
        self.items += 1
        self.talk.unplayed = self.chance.choice((None, (4.0, 3.0), (4.0, 0.2)))
        item = self.chance.choice((f"u{self.items}", f"u{self.items}", f"u{self.items}", None))
        await self._hear("input_audio_buffer.speech_started", item_id=item)

    async def _person_ends(self) -> None:
        item = f"u{self.items}"
        ending = self.chance.choice(("text", "text", "text", "empty", "failed", "muted"))
        if ending == "muted":
            await self.talk.handler.end_user_turn()
            return
        await self._hear("input_audio_buffer.speech_stopped", item_id=item)
        await self._hear("conversation.item.created", item=user_item(item))
        words = "conversation.item.input_audio_transcription"
        if self.chance.random() < 0.3:
            await self._hear(f"{words}.delta", item_id=item, delta="Some")
        if ending == "failed":
            await self._hear(f"{words}.failed", item_id=item)
            return
        text = "Something to say." if ending == "text" else ""
        await self._hear(f"{words}.completed", item_id=item, transcript=text)

    async def _whole_turn(self) -> None:
        await self._person_starts()
        await self._person_ends()

    async def _many_turns(self) -> None:
        """Enough turns, some with no words yet, to fill the talk."""
        for _ in range(12):
            self.items += 1
            item = f"u{self.items}"
            await self._hear("conversation.item.created", item=user_item(item))
            if self.chance.random() < 0.7:
                await self._hear(
                    "conversation.item.input_audio_transcription.completed",
                    item_id=item,
                    transcript="Go on.",
                )

    async def _block_comes(self) -> None:
        """The companion sends his block again, cut at one of the last items."""
        self.block_version += 1
        through = f"u{max(1, self.items - self.chance.randint(0, 3))}"
        block = Part(
            name="block",
            version=self.block_version,
            session=self.talk.handler.memory_read_at,
            value={"text": f"Block {self.block_version}.", "through": through, "top": 1},
            expires_at=None,
        )
        self.talk.handler.parts_changed(Fields(held={"block": block}))

    # --- the console --------------------------------------------------------------------------

    async def _microphone(self) -> None:
        await send_frame(self.talk, self.chance.randint(1, 9), channels=self.chance.choice((1, 2)))

    async def _glance(self) -> None:
        """A picture is taken beside whatever else goes on."""
        taking = glance(
            self.talk,
            picture_seconds=self.chance.choice((0.0, 0.3, 1.0)),
            at_open=self.chance.random() < 0.3,
        )
        task = asyncio.create_task(self._survive(taking))
        self.pictures.add(task)
        task.add_done_callback(self.pictures.discard)
        await asyncio.sleep(0)

    async def _survive(self, taking: Awaitable[None]) -> None:
        try:
            await taking
        except (RuntimeError, ConnectionClosedError) as error:
            self.talk.recording.add("glance failed", type(error).__name__)

    async def _reply_heard(self) -> None:
        pushed_at = now_seconds() - self.chance.choice((0.0, 0.002, 1.0, 31.0))
        heard_at = pushed_at + self.chance.choice((0.1, 1.0, 31.0))
        self.talk.handler.mark_reply_heard(pushed_at, heard_at)

    async def _console_call(self) -> None:
        handler = self.talk.handler
        call = self.chance.choice(
            (
                *("say", "say", "interrupt", "interrupt", "ask", "type", "note", "note now"),
                *("thought", "thought again", "instructions"),
            )
        )
        # With no session open the handler refuses the call; on a failing one the send raises.
        with suppress(RuntimeError, ConnectionClosedError):
            if call == "say":
                await handler.say("The bread is ready.")
            elif call == "interrupt":
                await handler.cancel_response()
            elif call == "ask":
                self.talk.recording.add("asked", await handler.request_reply())
            elif call == "type":
                await handler.type_text("Typed words.")
            elif call == "instructions":
                handler.want_instructions("a session opened on a live connection")
            elif call.startswith("thought"):
                self.thoughts += call == "thought"
                await handler.answer_thought(f"t{self.thoughts}", "Sam", "Hello.", [], [])
            else:
                handler.add_note("Sam has come in.", now=call == "note now")

    async def _sends_fail(self) -> None:
        """The connection takes no message for a moment."""
        connection = self.talk.connection
        connection.is_lost = True
        await self._console_call()
        await self._tool_call()
        await self.talk.wait(self.chance.choice((0.0, 0.2)))
        connection.is_lost = False

    async def _session_change(self) -> None:
        """The session ends, one way or another, and mostly a new one opens."""
        ending = self.chance.choice(("lost", "over", "closed", "closed"))
        if ending == "closed":
            self.talk.connection.answers_close = self.chance.random() < 0.5
            await self.talk.close_session()
        elif ending == "over":
            self.talk.connection.feed(None)
        else:
            await self.talk.lose_session()
        await self.talk.wait(self.chance.choice((0.01, 2.0)))
        self.replies.clear()
        self.block_version = 0
        await self.talk.open_session()

    async def _event_fails(self) -> None:
        """The handling of an event raises, and he connects again."""
        self.talk.listening_fails = True
        await self._person_starts()
        await self.talk.settle()
        self.talk.listening_fails = False
        await self.talk.wait(self.chance.choice((0.01, 2.0)))
        self.replies.clear()
        self.block_version = 0
        await self.talk.open_session()

    async def _close_while_connecting(self) -> None:
        """The session closes at any moment of the next one's connect, and then one opens."""
        await self.talk.close_session()
        self.talk.build_seconds, self.talk.open_seconds = 0.2, 0.2
        self.talk.begin_session()
        await self.talk.wait(self.chance.choice((0.1, 0.3, 0.41, 0.6)))
        await self._console_call()
        await self.talk.close_session()
        await self.talk.wait(1.0)
        await self.talk.close_session()
        self.talk.build_seconds = self.talk.open_seconds = 0.0
        self.replies.clear()
        self.block_version = 0
        await self.talk.open_session()


def main(count: int, output: Path) -> None:
    """Write what the handler did in each of `count` talks."""
    with output.open("w", encoding="utf-8") as out:
        for seed in range(count):
            lines = random_talk(seed).lines
            out.write(f"# seed {seed}: {len(lines)} lines\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
