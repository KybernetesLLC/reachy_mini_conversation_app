"""Speech capability: whether he says a reply aloud, decided as its transcript arrives.

A reply's sound can come before enough of its words to know whether they are words at all. So the
gate holds a new reply's sound until its transcript decides: `spoken_check` judges the text so
far, and the sound is then played, or dropped with the rest of the reply. A reply is held for a
moment only. If it is still undecided then, it plays, and a leak found later flushes what is left.

See: docs/formal/conversation/model.md
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Literal

from reachy_companion.speech.speech_ports import AudioFrame
from reachy_companion.speech.spoken_check import (
    CUT,
    CUT_AND_EXECUTE,
    PLAY_AND_LOG,
    UNDECIDED,
    ToolNames,
    Verdict,
    ends_in_open_call,
    judge,
    without_calls,
)

from reachy_mini_conversation_app.leaked_markup import LeakedMarkup

logger = logging.getLogger(__name__)

HOLD_SECONDS = 0.3  # the longest an undecided reply's sound is held
# A reply that is so far only a tool's name or bare tag is judged on its whole transcript, as words
# may follow. That comes after the sound: up to 0.95 s after its start for a tag, 0.48 s for a name.
NAME_HOLD_SECONDS = 1.5

# hold: nothing is decided and the sound waits. open: still undecided, and the sound plays.
# pass: it is a reply, or there is none. cut: the sound is dropped.
type _State = Literal["hold", "open", "pass", "cut"]


class ReplyGate:
    """The reply being judged: its words so far, its held sound and what was decided."""

    def __init__(
        self,
        leaks: LeakedMarkup,
        *,
        play: Callable[[AudioFrame], None],
        flush: Callable[[], object],
    ) -> None:
        """Start with no reply: sound plays.

        Args:
            leaks: Takes each leaked call.
            play: Queues sound for the player.
            flush: Empties the player.
        """
        self._leaks = leaks
        self._play = play
        self._flush = flush
        self._names = ToolNames()
        self._state: _State = "pass"
        self._text = ""
        self._cut_kind: str | None = None
        self._is_transcript_whole = False
        self._has_sound = False
        self._held: list[AudioFrame] = []
        self._held_at = 0.0  # when the first held piece came (monotonic seconds)
        self._is_any_played = False  # this reply put sound on the player
        self._waits_on_name = False
        self._timer: asyncio.Task[None] | None = None

    @property
    def names(self) -> ToolNames:
        """The tool names a reply of this session may leak."""
        return self._names

    @property
    def cut_kind(self) -> str | None:
        """What the reply was cut for ("leaked tool call"), or None if it was not cut."""
        return self._cut_kind

    @property
    def is_cut(self) -> bool:
        """Whether the reply's sound is being dropped."""
        return self._state == "cut"

    @property
    def has_sound(self) -> bool:
        """Whether any sound of the reply has come, played or not."""
        return self._has_sound

    @property
    def is_marked(self) -> bool:
        """Whether the reply was cut or has a tool call in its words, so that it leaves the talk."""
        if self._cut_kind is not None:
            return True
        return bool(self._text) and (
            without_calls(self._text, self._names) != self._text
            or ends_in_open_call(self._text, self._names)
        )

    # --- a session --------------------------------------------------------------------------

    def session_opened(self, names: ToolNames) -> None:
        """Take the tool names that a reply of the new session may leak."""
        self._names = names

    def session_closed(self) -> None:
        """Drop the held sound of a reply that will not be finished."""
        self.drop_held()
        self._state = "pass"

    # --- a reply, from its created event to its done ---------------------------------------

    def response_created(self) -> None:
        """Hold a new response's sound until its transcript decides."""
        self.drop_held()
        self._state = "hold"
        self._text = ""
        self._cut_kind = None
        self._is_transcript_whole = False
        self._has_sound = False
        self._is_any_played = False
        self._waits_on_name = False

    def take_sound(self, frame: AudioFrame) -> None:
        """Play, hold or drop a piece of the reply's sound."""
        self._has_sound = True
        if self._state == "cut":
            return
        if self._state == "hold":
            if not self._held:
                self._held_at = time.monotonic()
                self._stop_timer()
                self._timer = asyncio.create_task(self._release_when_late())
            self._held.append(frame)
            return
        self._play(frame)
        if self._state == "open":
            self._is_any_played = True

    async def _release_when_late(self) -> None:
        """Play the held sound if the transcript has not decided in time."""
        await asyncio.sleep(HOLD_SECONDS)
        if self._state == "hold" and self._waits_on_name:
            await asyncio.sleep(max(0.0, NAME_HOLD_SECONDS - HOLD_SECONDS))
        if self._state == "hold":
            logger.info(
                "reply audio released after %.0f ms with no verdict (%d chars)",
                (time.monotonic() - self._held_at) * 1000,
                len(self._text),
            )
            self._timer = None  # this task, which the release would cancel
            self._release("open")

    def add_words(self, words: str) -> None:
        """Judge the reply again with the next words of its transcript."""
        self._judge(self._text + words, final=False)

    def take_transcript(self, transcript: str) -> None:
        """Judge the reply on its whole transcript."""
        self._is_transcript_whole = True
        self._judge(transcript, final=True)

    def response_done(self) -> None:
        """Judge the reply for the last time, and play what is still held.

        If its whole transcript never came, what did come is judged as the whole.
        """
        if not self._is_transcript_whole and (self._text or self._has_sound):
            logger.warning(
                "output gate: reply judged at response.done with no transcript.done "
                "(%d chars, audio=%s, gate=%s)",
                len(self._text),
                self._has_sound,
                self._state,
            )
        self._judge(self._text, final=not self._is_transcript_whole)
        if self._state == "hold":  # sound with no words: a reply
            self._release("pass")

    def drop_held(self) -> None:
        """Drop the sound not yet played: a person cut in, or the companion interrupted."""
        self._stop_timer()
        self._held = []

    # --- the decision -----------------------------------------------------------------------

    def _judge(self, text: str, *, final: bool) -> None:
        """Take the reply's transcript so far, and release or cut the reply if it decides.

        Args:
            text: The transcript so far. It is kept after the release too, for the scrub.
            final: Whether it is whole: a bare tool name is judged only then.
        """
        if self._state == "cut":
            return
        self._text = text
        if self._state == "pass" and not final:
            return
        verdict = judge(text, self._names, final=final)
        self._waits_on_name = verdict.waits_on_name
        is_leak = verdict.action in (CUT, CUT_AND_EXECUTE)
        if verdict.action == PLAY_AND_LOG or (self._state == "pass" and is_leak):
            for call in verdict.calls:  # spoken, or already heard: too late to cut
                self._leaks.call_heard(call)
        if self._state not in ("hold", "open"):
            return
        if is_leak:
            self._cut(verdict)
        elif verdict.action != UNDECIDED:
            self._release("pass")

    def _cut(self, verdict: Verdict) -> None:
        """Drop the reply: its held sound, what it put on the player, and all that follows."""
        self._cut_kind = verdict.kind or "leaked tool call"
        logger.warning("spoken artifact cut (%s): %r", self._cut_kind, self._text.strip())
        for call in verdict.calls:
            self._leaks.call_cut(call)
        self.drop_held()
        self._state = "cut"
        if self._is_any_played:  # else the player holds only the end of the reply before
            self._flush()

    def _release(self, state: Literal["open", "pass"]) -> None:
        """Play the held sound in order, and let the rest through."""
        self._stop_timer()
        if self._held:
            logger.debug(
                "reply audio held %.0f ms before its transcript decided",
                (time.monotonic() - self._held_at) * 1000,
            )
            self._is_any_played = True
        for frame in self._held:
            self._play(frame)
        self._held = []
        self._state = state

    def _stop_timer(self) -> None:
        """Stop the wait that would release the held sound."""
        if self._timer is not None and not self._timer.done():
            self._timer.cancel()
        self._timer = None
