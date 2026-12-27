"""Speech capability: when the person's last turn was heard, first answered, and first sounded.

The times are for the latency lines in the log, and two decisions read them. The first response
after a person's transcript is the one that answers them, and no filler is spoken once a reply to
them has sounded.

See: docs/formal/conversation/model.md
"""

from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)


class TurnMarks:
    """The times of the person's last turn (`time.perf_counter`), each None until it happens."""

    def __init__(self) -> None:
        """Start with no turn."""
        self._transcript_at: float | None = None
        self._response_created_at: float | None = None
        self._first_sound_at: float | None = None
        self._search_answer_pending = False

    @property
    def awaits_response(self) -> bool:
        """Whether the person's transcript has come and no response has been created since."""
        return self._transcript_at is not None and self._response_created_at is None

    @property
    def has_sounded(self) -> bool:
        """Whether a reply to the person's turn has begun to sound."""
        return self._first_sound_at is not None

    def session_opened(self) -> None:
        """Forget the last session's turn, so its reply is not taken for this session's first.

        The first sound's time is kept: it is cleared by the person's next turn.
        """
        self._transcript_at = self._response_created_at = None

    def speech_started(self) -> None:
        """Forget the turn before: the person speaks again."""
        self._transcript_at = self._response_created_at = self._first_sound_at = None

    def transcript_came(self) -> None:
        """Mark the end of the person's turn."""
        self._transcript_at = time.perf_counter()
        self._response_created_at = self._first_sound_at = None

    def response_created(self) -> bool:
        """Mark a response's start; return whether it is the first since the person's transcript.

        A thought's response is never given here: it answers nobody in the room.
        """
        if self._transcript_at is None or self._response_created_at is not None:
            return False
        self._response_created_at = time.perf_counter()
        logger.info(
            "Turn latency: response.created %.0f ms after user transcript",
            (self._response_created_at - self._transcript_at) * 1000,
        )
        return True

    def search_result_came(self) -> None:
        """Note that a search has its result: the next sound begins the answer."""
        self._search_answer_pending = True

    def sound_came(self) -> None:
        """Mark a reply's sound: the turn's first, and the first after a search's result."""
        if self._transcript_at is None:
            return
        if self._first_sound_at is None:
            self._first_sound_at = time.perf_counter()
            logger.info(
                "Turn latency: first audio delta %.0f ms after user transcript",
                (self._first_sound_at - self._transcript_at) * 1000,
            )
        if self._search_answer_pending:
            self._search_answer_pending = False
            logger.info(
                "search answer: first audio %.0f ms after the user's transcript",
                (time.perf_counter() - self._transcript_at) * 1000,
            )
