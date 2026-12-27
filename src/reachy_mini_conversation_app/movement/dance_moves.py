"""Body: the library's moves, dances and recorded emotions, as moves the movement loop can play.

Both are choreographed about a body facing front, so each says `relative_to_body`: the move queue
turns it by the body's yaw as it starts. A dance asked for by the supervisor also says
`ends_on_release`: a release ends it as it ends a hold.
"""

from __future__ import annotations

import bisect
import logging
import math
import time
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from reachy_mini.motion.move import Move
from reachy_mini.motion.recorded_move import RecordedMoves
from reachy_mini_dances_library.dance_move import DanceMove

from reachy_mini_conversation_app.movement.full_body_pose import level_head

logger = logging.getLogger(__name__)

# What a library's move returns for one moment. The antennas are a tuple or an array, or None to
# leave them at the move queue's rest.
LibraryPose = tuple[NDArray[np.float64], NDArray[np.float64] | None, float]


class DanceQueueMove(Move):
    """One move of the dance library, at a tempo, length and size of its own.

    Args:
        move_name: The move's name in the library.
        bpm: Its tempo; the library's when None.
        beats: How many beats it plays; the library's length when None.
        amplitude: What its amplitudes are multiplied by, the antennas' left as they are.
        antennas: False keeps the antennas still.

    Attributes:
        dance_move: The library's move.
        move_name: The move's name in the library.
        ends_on_release: Whether a release ends it; the model's own dances are left alone.
    """

    relative_to_body = True
    ends_on_release = False

    def __init__(
        self,
        move_name: str,
        *,
        bpm: float | None = None,
        beats: int | None = None,
        amplitude: float = 1.0,
        antennas: bool = True,
    ) -> None:
        """Take a move from the library; the class docstring gives the arguments."""
        self.dance_move = DanceMove(move_name)
        self.move_name = move_name
        self._beats = beats
        self._moves_antennas = antennas
        if bpm is not None:
            self.dance_move.default_bpm = float(bpm)
        if amplitude != 1.0 or not antennas:
            # A new dict: the library shares its own among every move of that name.
            self.dance_move.move_params = _scaled(
                self.dance_move.move_params, amplitude, moves_antennas=antennas
            )

    @property
    def duration(self) -> float:
        """How long it plays, in seconds."""
        if self._beats is not None:
            return float(self._beats) * 60.0 / float(self.dance_move.default_bpm)
        return float(self.dance_move.duration)

    def evaluate(self, t: float) -> LibraryPose:
        """Return the pose at the move's own time `t`, or a level one when it cannot be computed."""
        try:
            head, antennas, yaw = _library_pose(self.dance_move.evaluate(t))
        except Exception as error:  # isolation boundary: a bad move must not end the movement loop
            logger.debug("the dance move's traceback", exc_info=True)
            _tell_dance_failed(self.move_name, t, error)
            return _level_pose()
        # Still antennas are not commanded to 0: that is 10 degrees off the pose he holds, and the
        # supervisor would take the change for a press.
        return head, antennas if self._moves_antennas else None, yaw


def _scaled(
    parameters: dict[str, object], amplitude: float, *, moves_antennas: bool
) -> dict[str, object]:
    """Return a copy of a dance's parameters with its amplitudes multiplied by `amplitude`."""
    scaled = dict(parameters)
    for key, value in parameters.items():
        is_amplitude = "amp" in key and not key.startswith("antenna_")
        if is_amplitude and isinstance(value, (int, float, np.floating)):
            scaled[key] = float(value) * amplitude
    if not moves_antennas and "antenna_amplitude_rad" in scaled:
        scaled["antenna_amplitude_rad"] = 0.0
    return scaled


def _library_pose(pose: LibraryPose) -> LibraryPose:
    """Return a library's pose with its antennas as an array."""
    head, antennas, yaw = pose
    if isinstance(antennas, tuple):
        antennas = np.array([antennas[0], antennas[1]])
    return head, antennas, yaw


def _level_pose() -> LibraryPose:
    """Return the pose with everything level and facing front."""
    return level_head(), np.array([0.0, 0.0], dtype=np.float64), 0.0


def _tell_dance_failed(name: str, t: float, error: Exception) -> None:
    """Log a failure without its traceback, since it can repeat at every step of the loop."""
    logger.error("Error evaluating dance move '%s' at t=%s: %s", name, t, error)


class GridDanceMove(Move):
    """A dance of several steps as one move, each step placed on the music's beat.

    The first step starts on the first beat of the grid at or after the dance's first evaluation,
    and holds its opening pose until then. Every later step starts on its own beat, so no time is
    lost between steps.

    Args:
        steps: The dance's moves, each already at the grid's tempo.
        grid_at: The wall time of one beat of the grid, before or after now.
        period_s: The seconds from one beat to the next.
        clock: The wall clock. The grid comes from another process, so it is in wall time.

    Attributes:
        steps: The dance's moves.
        clock: The wall clock.
        wait_s: The seconds until the first step starts; None until the first evaluation.
    """

    relative_to_body = True
    ends_on_release = True

    def __init__(
        self,
        steps: Sequence[DanceQueueMove],
        *,
        grid_at: float,
        period_s: float,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Place `steps` on a grid; the class docstring gives the arguments."""
        self.steps = steps
        self.clock = clock
        self.wait_s: float | None = None
        self._grid_at = float(grid_at)
        self._period_seconds = float(period_s)
        self._steps_seconds = sum(step.duration for step in steps)
        self._starts: list[float] = []

    @property
    def duration(self) -> float:
        """The wait for the first beat, at most one beat until it is known, and the steps."""
        wait_seconds = self._period_seconds if self.wait_s is None else self.wait_s
        return wait_seconds + self._steps_seconds

    def evaluate(self, t: float) -> LibraryPose:
        """Return the pose of the step playing at the dance's own time `t`."""
        wait_seconds = self._place(t) if self.wait_s is None else self.wait_s
        if t < wait_seconds:
            return self.steps[0].evaluate(0.0)
        playing = max(0, bisect.bisect_right(self._starts, t) - 1)
        step = self.steps[playing]
        return step.evaluate(min(t - self._starts[playing], step.duration))

    def _place(self, t: float) -> float:
        """Set each step's start on the grid, `t` seconds into the dance; return the wait."""
        began_at = self.clock() - t
        # A dance that begins on a beat, but for rounding, starts on that beat and not the next.
        beats = math.ceil((began_at - self._grid_at) / self._period_seconds - 1e-9)
        wait_seconds = self._grid_at + beats * self._period_seconds - began_at
        start = wait_seconds
        for step in self.steps:
            self._starts.append(start)
            start += step.duration
        self.wait_s = wait_seconds
        return wait_seconds


class EmotionQueueMove(Move):
    """One recorded emotion.

    Args:
        emotion_name: The emotion's name in the library.
        recorded_moves: The library.

    Attributes:
        emotion_name: The emotion's name in the library.
    """

    relative_to_body = True

    def __init__(self, emotion_name: str, recorded_moves: RecordedMoves) -> None:
        """Take an emotion from the library of recorded moves."""
        self._emotion = recorded_moves.get(emotion_name)
        self.emotion_name = emotion_name

    @property
    def duration(self) -> float:
        """How long it plays, in seconds."""
        return float(self._emotion.duration)

    def evaluate(self, t: float) -> LibraryPose:
        """Return the pose at the move's own time `t`, or a level one when it cannot be computed."""
        try:
            return _library_pose(self._emotion.evaluate(t))
        except Exception as error:  # isolation boundary: a bad move must not end the movement loop
            logger.debug("the emotion's traceback", exc_info=True)
            _tell_emotion_failed(self.emotion_name, t, error)
            return _level_pose()


def _tell_emotion_failed(name: str, t: float, error: Exception) -> None:
    """Log a failure without its traceback, since it can repeat at every step of the loop."""
    logger.error("Error evaluating emotion '%s' at t=%s: %s", name, t, error)
