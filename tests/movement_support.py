"""What the tests of the movement package share: a clock moved by hand and stand-in robots."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from reachy_companion.perception import facing
from reachy_mini.utils import create_head_pose
from reachy_mini.utils.interpolation import distance_between_poses

from reachy_mini_conversation_app.movement.full_body_pose import (
    EASE_ANTENNA_SPEED,
    EASE_HEAD_TURN_SPEED,
    FullBodyPose,
)
from reachy_mini_conversation_app.movement.movement_loop import STEP_SECONDS, MovementManager

LEVEL: FullBodyPose = (create_head_pose(0, 0, 0, 0, 0, 0), (0.0, 0.0), 0.0)
# The supervisor's hold in a conversation, about.
ATTENTIVE = create_head_pose(0, 0, 0, 0, -6, 0, degrees=True)


class FixedClock:
    """A clock that goes on only when a test says so."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class StandInRobot:
    """A robot that goes where it is told, and takes nothing while its link is down."""

    def __init__(self, pose: FullBodyPose = LEVEL) -> None:
        self.client: object = None
        self.is_up = True
        self.is_readable = True
        self.pose = pose
        self.poses = [pose]

    def set_target(self, head: np.ndarray, antennas: tuple[float, float], body_yaw: float) -> None:
        if not self.is_up:
            raise ConnectionError("Lost connection with the server.")
        self.pose = (np.asarray(head), (float(antennas[0]), float(antennas[1])), float(body_yaw))
        self.poses.append(self.pose)

    def get_current_head_pose(self) -> np.ndarray:
        self._check_readable()
        return self.pose[0]

    def get_current_joint_positions(self) -> tuple[list[float], list[float]]:
        self._check_readable()
        return [self.pose[2]] + [0.0] * 6, list(self.pose[1])

    def _check_readable(self) -> None:
        if not self.is_readable:
            raise AssertionError("No head pose received yet.")


def facing_pose(yaw_degrees: float, antenna: float = 0.0) -> FullBodyPose:
    """Return a pose with the head and body turned to one yaw, the antennas mirrored."""
    head = create_head_pose(0, 0, 0, 0, 0, yaw_degrees)
    return head, (antenna, -antenna), math.radians(yaw_degrees)


def pitched(pitch: float) -> np.ndarray:
    """Return a head pose pitched by `pitch` radians."""
    return create_head_pose(0, 0, 0, 0, pitch, 0, degrees=False)


def yaw_of(head: np.ndarray) -> float:
    """Return the yaw of a head pose with no pitch or roll, radians."""
    return math.atan2(head[1, 0], head[0, 0])


def run_steps(manager: MovementManager, clock: FixedClock, seconds: float) -> None:
    """Take the loop's steps for `seconds` on the calling thread, at the loop's rate."""
    for _ in range(max(1, round(seconds / STEP_SECONDS))):
        manager._step(clock.now)
        clock.now += STEP_SECONDS


def assert_no_jump(poses: list[FullBodyPose]) -> None:
    """Check that no part went further between two poses than its speed allows in one step."""
    step_seconds = 1.01 * STEP_SECONDS
    for before, after in pairwise(poses):
        assert distance_between_poses(before[0], after[0])[1] <= EASE_HEAD_TURN_SPEED * step_seconds
        for antenna in (0, 1):
            moved = abs(after[1][antenna] - before[1][antenna])
            assert moved <= EASE_ANTENNA_SPEED * step_seconds
        assert abs(after[2] - before[2]) <= facing.TURN_SPEED * step_seconds
