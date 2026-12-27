"""Body: his antennas stand still while he listens, and ease back to the move's own afterwards.

This part owns whether he listens, the antennas he froze and how far they have eased back. The
movement loop calls it on its own thread.
"""

from __future__ import annotations

from collections.abc import Callable

Antennas = tuple[float, float]  # [right, left] radians

# Changes closer together than this are not all applied: the last one asked for is, once it passes.
DEBOUNCE_SECONDS = 0.15
EASE_BACK_SECONDS = 0.4


class ListeningAntennas:
    """The antennas to send, given the move's own and whether he listens.

    Args:
        still: Where the antennas are at the start.
        clock: A clock that does not go backwards, in seconds.

    Attributes:
        is_listening: Whether he listens.
    """

    def __init__(self, still: Antennas, clock: Callable[[], float]) -> None:
        """Start not listening, with the antennas free."""
        self.is_listening = False
        self._still = still
        self._now = clock
        self._changed_at = clock()
        # A change asked for inside the debounce. It is kept, never dropped: a lost stop would
        # leave him listening for good, and he does not breathe while he listens.
        self._deferred: bool | None = None
        self._share_back = 1.0  # 0 at the still antennas, 1 at the move's own
        self._eased_at = clock()

    def ask(self, *, listening: bool, sent: Antennas) -> bool:
        """Listen or stop, now or once the debounce has passed.

        Args:
            listening: Whether he is to listen.
            sent: The antennas last sent, which is where they stand still.

        Returns:
            Whether he began or stopped listening now.
        """
        if self._is_too_soon():
            self._deferred = listening if listening != self.is_listening else None
            return False
        self._deferred = None
        return self._apply(listening=listening, sent=sent)

    def apply_deferred(self, sent: Antennas) -> bool:
        """Apply the change that waits, if its time has come; return whether he changed."""
        if self._deferred is None or self._is_too_soon():
            return False
        listening, self._deferred = self._deferred, None
        return self._apply(listening=listening, sent=sent)

    def _is_too_soon(self) -> bool:
        """Return whether the last change is closer than the debounce."""
        return self._now() - self._changed_at < DEBOUNCE_SECONDS

    def _apply(self, *, listening: bool, sent: Antennas) -> bool:
        """Listen or stop now; return whether that is a change."""
        self._changed_at = self._now()
        if listening == self.is_listening:
            return False
        self.is_listening = listening
        self._eased_at = self._changed_at
        self._share_back = 0.0
        if listening:
            self._still = sent
        return True

    def stand_at(self, antennas: Antennas) -> None:
        """Take `antennas` as where they stand still, and where an ease back starts."""
        self._still = antennas

    def antennas_to_send(self, wanted: Antennas) -> Antennas:
        """Return the antennas to send at this step for a move that wants `wanted`.

        A held pose's own antennas are sent as they are, so the loop does not ask here while a
        hold plays.
        """
        now = self._now()
        since_last_step, self._eased_at = max(0.0, now - self._eased_at), now
        if self.is_listening:
            self._share_back = 0.0
            return self._still
        share = min(1.0, self._share_back + since_last_step / EASE_BACK_SECONDS)
        self._share_back = share
        antennas = (
            self._still[0] * (1.0 - share) + wanted[0] * share,
            self._still[1] * (1.0 - share) + wanted[1] * share,
        )
        if share >= 1.0:
            self._still = wanted
        return antennas
