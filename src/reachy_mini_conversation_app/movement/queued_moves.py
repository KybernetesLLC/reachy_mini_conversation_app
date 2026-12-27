"""Body: the moves made from poses: a held pose, a sequence of poses, and one ease to a pose.

Each is a `Move` of the robot's SDK: the movement loop asks it for the pose at the move's own time.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from reachy_companion.base.numeric import clamp
from reachy_companion.body.pose_targets import Seconds
from reachy_mini.motion.move import Move
from reachy_mini.utils.interpolation import linear_pose_interpolation

from reachy_mini_conversation_app.movement.full_body_pose import FullBodyPose, level_head, turned

logger = logging.getLogger(__name__)

# What a move returns for one moment: the head pose (4x4), the antennas and the body's yaw.
MovePose = tuple[NDArray[np.float64], NDArray[np.float64], float]

# One frame of a pose sequence: the head pose, the antennas [right, left], the body's yaw (None:
# the yaw the sequence starts from), the seconds to ease into it and the seconds to hold it.
SequenceFrame = tuple[NDArray[np.float64], tuple[float, float], float | None, float, float]


class HoldPoseMove(Move):
    """An ease to a pose, which is then held exactly until another move takes its place.

    Args:
        target: The pose to hold.
        start: The pose to ease from.
        ease_seconds: How long the ease lasts.

    Attributes:
        target: The pose to hold.
        start: The pose the ease starts from.
    """

    def __init__(self, target: FullBodyPose, start: FullBodyPose, ease_seconds: float) -> None:
        """Hold `target`, eased into from `start`."""
        self.target = target
        self.start = start
        self._ease_seconds = ease_seconds
        self._antennas = np.array(target[1], dtype=np.float64)
        self._start_antennas = np.array(start[1], dtype=np.float64)
        # The ease runs in the body's frame. In the world frame the shortest way round for the head
        # can be the opposite of the body's, which takes the head past what the neck can reach.
        self._head_on_body = turned(target[0], -target[2])
        self._start_head_on_body = turned(start[0], -start[2])

    @property
    def duration(self) -> float:
        """Endless: a hold ends only when it is released or replaced."""
        return math.inf

    def evaluate(self, t: float) -> MovePose:
        """Return the pose at the move's own time `t`: on the way, then the held pose exactly."""
        head, _, yaw = self.target
        if t >= self._ease_seconds:
            return head, self._antennas, yaw
        share = t / self._ease_seconds
        antennas = (1 - share) * self._start_antennas + share * self._antennas
        yaw_now = (1 - share) * self.start[2] + share * yaw
        head_on_body = linear_pose_interpolation(
            self._start_head_on_body, self._head_on_body, share
        )
        return turned(head_on_body, yaw_now), antennas, yaw_now


class PoseSequenceMove(Move):
    """A gesture of several poses as one move: each is eased into and held, in turn.

    It ends on the last frame.

    Args:
        frames: The poses in order, with their times.
        start: The pose the first ease starts from.
    """

    def __init__(self, frames: Sequence[SequenceFrame], start: FullBodyPose) -> None:
        """Play `frames` from `start`."""
        self.frames = [
            (head, antennas, start[2] if yaw is None else yaw, ease_seconds, hold_seconds)
            for head, antennas, yaw, ease_seconds, hold_seconds in frames
        ]
        self.start = start

    @property
    def duration(self) -> float:
        """The sum of every frame's ease and hold, in seconds."""
        return float(sum(ease + hold for _, _, _, ease, hold in self.frames))

    def evaluate(self, t: float) -> MovePose:
        """Return the pose at the move's own time `t`: easing into a frame, or holding one."""
        head_from, antennas_from, yaw_from = self.start
        frame_start = 0.0
        for head, antennas, yaw, ease_seconds, hold_seconds in self.frames:
            if t < frame_start + ease_seconds:
                share = (t - frame_start) / ease_seconds
                return (
                    linear_pose_interpolation(head_from, head, share),
                    (1 - share) * np.asarray(antennas_from, dtype=np.float64)
                    + share * np.asarray(antennas, dtype=np.float64),
                    (1 - share) * yaw_from + share * yaw,
                )
            frame_start += ease_seconds
            if t < frame_start + hold_seconds:
                break
            frame_start += hold_seconds
            head_from, antennas_from, yaw_from = head, antennas, yaw
        return head, np.asarray(antennas, dtype=np.float64), yaw


class GotoQueueMove(Move):
    """One straight ease from a pose to another.

    Args:
        target_head_pose: The head pose to go to.
        start_head_pose: The head pose to start from; a level head facing front when None.
        target_antennas: The antennas to go to, [right, left] radians.
        start_antennas: The antennas to start from; 0 when None.
        target_body_yaw: The body yaw to go to, radians.
        start_body_yaw: The body yaw to start from; 0 when None.
        duration: How long it takes.
    """

    def __init__(
        self,
        target_head_pose: NDArray[np.float64],
        start_head_pose: NDArray[np.float64] | None = None,
        target_antennas: tuple[float, float] = (0, 0),
        *,
        start_antennas: tuple[float, float] | None = None,
        target_body_yaw: float = 0,
        start_body_yaw: float | None = None,
        duration: Seconds = 1.0,
    ) -> None:
        """Go from one pose to another; the class docstring gives the arguments."""
        self._seconds = duration
        self._start_head = level_head() if start_head_pose is None else start_head_pose
        self._target_head = target_head_pose
        self._start_antennas = start_antennas or (0, 0)
        self._target_antennas = target_antennas
        self._start_yaw = start_body_yaw or 0
        self._target_yaw = target_body_yaw

    @property
    def duration(self) -> float:
        """How long it takes, in seconds."""
        return self._seconds

    def evaluate(self, t: float) -> MovePose:
        """Return the pose at the move's own time `t`, or the target when it cannot be computed."""
        try:
            return self._pose_at(clamp(t / self._seconds, 0, 1))
        except Exception as error:  # isolation boundary: a bad pose must not end the movement loop
            logger.debug("the goto move's traceback", exc_info=True)
            _tell_goto_failed(t, error)
            antennas = np.array(self._target_antennas, dtype=np.float64)
            return self._target_head.astype(np.float64), antennas, self._target_yaw

    def _pose_at(self, share: float) -> MovePose:
        """Return the pose at a share, 0 to 1, of the way."""
        start_right, start_left = self._start_antennas
        target_right, target_left = self._target_antennas
        antennas = [
            start_right + (target_right - start_right) * share,
            start_left + (target_left - start_left) * share,
        ]
        return (
            linear_pose_interpolation(self._start_head, self._target_head, share),
            np.array(antennas, dtype=np.float64),
            self._start_yaw + (self._target_yaw - self._start_yaw) * share,
        )


def _tell_goto_failed(t: float, error: Exception) -> None:
    """Log a failure without its traceback, since it can repeat at every step of the loop."""
    logger.error("Error evaluating goto move at t=%s: %s", t, error)
