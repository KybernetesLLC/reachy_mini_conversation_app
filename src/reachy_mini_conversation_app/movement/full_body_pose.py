"""Body: a pose of his whole body as the movement loop sends it, and how fast an ease may move it.

A head pose is in the world frame, as the robot's SDK takes it, so a head that keeps its place on
a turned body carries the body's yaw.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from reachy_mini.utils import create_head_pose

# The head pose (4x4), the antennas as [right, left] and the body's yaw, both in radians. A pose
# is never changed in place, so its parts may be shared.
FullBodyPose = tuple[NDArray[np.float64], tuple[float, float], float]

# How fast an ease may move each part on average, slow enough that he does not spring up from the
# fold. A minimum-jerk ease peaks near 1.9 times these.
EASE_ANTENNA_SPEED = 1.2  # radians a second
EASE_HEAD_SPEED = 0.03  # metres a second
EASE_HEAD_TURN_SPEED = 0.4  # radians a second


def level_head() -> NDArray[np.float64]:
    """Return the head pose with the head level, centred and facing front."""
    level: NDArray[np.float64] = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
    return level


def turned(head: NDArray[np.float64], yaw: float) -> NDArray[np.float64]:
    """Return a head pose turned by `yaw` radians about the vertical axis."""
    turn: NDArray[np.float64] = create_head_pose(0, 0, 0, 0, 0, yaw, degrees=False)
    return turn @ head


def clone_full_body_pose(pose: FullBodyPose) -> FullBodyPose:
    """Return a copy of a pose that shares no array with it."""
    head, antennas, body_yaw = pose
    return head.copy(), (float(antennas[0]), float(antennas[1])), float(body_yaw)
