"""Body: the one place that sends his pose to the robot.

It keeps the body inside its limits, and after a lost link it brings him from where the robot is
to the pose the movement loop wants with no jump. This part owns the last pose sent and whether he
is still catching up. The movement loop calls it on its own thread.

See: docs/formal/posture
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from reachy_companion.perception import facing
from reachy_mini import ReachyMini
from reachy_mini.io.ws_client import WSClient
from reachy_mini.utils.interpolation import distance_between_poses, linear_pose_interpolation

from reachy_mini_conversation_app.movement.full_body_pose import (
    EASE_ANTENNA_SPEED,
    EASE_HEAD_SPEED,
    EASE_HEAD_TURN_SPEED,
    FullBodyPose,
    clone_full_body_pose,
    level_head,
    turned,
)

logger = logging.getLogger(__name__)

# How often the movement loop sends a pose.
CONTROL_LOOP_FREQUENCY_HZ = 60.0
# The body's commanded limits, radians; positive is his left. The daemon passes a body yaw straight
# to the motor, so nothing after this module would stop a turn past them.
BODY_YAW_LOW, BODY_YAW_HIGH = -facing.BODY_COMMAND_RIGHT, facing.BODY_COMMAND_LEFT
# The most a body past a limit comes back in one send, radians.
BODY_INWARD_STEP = facing.TURN_SPEED / CONTROL_LOOP_FREQUENCY_HZ

SEND_ERROR_LOG_SECONDS = 1.0  # between two log lines of a send that keeps failing


class RobotOutput:
    """Sends poses to the robot, and knows the last one it took.

    Args:
        robot: The robot.
        clock: A clock that does not go backwards, in seconds.

    Attributes:
        last_sent: The last pose the robot took, or the pose it reported when that was read since.
    """

    def __init__(self, robot: ReachyMini, clock: Callable[[], float]) -> None:
        """Begin at a level pose, with nothing sent."""
        self.last_sent: FullBodyPose = (level_head(), (0.0, 0.0), 0.0)
        self._robot = robot
        self._now = clock
        # Set while the daemon takes no commands, and until he is back at the loop's pose.
        self._is_catching_up = False
        self._error_logged_at = 0.0
        self._errors_not_logged = 0

    def read_start_pose(self) -> FullBodyPose | None:
        """Take the robot's present pose as the last one sent, so that the start is no jump.

        Returns:
            The pose, or None when the robot reports none.
        """
        try:
            pose = self._present_pose()
        except Exception as error:  # isolation boundary: he starts from a level pose instead
            logger.warning(
                "Could not read the robot's pose at start; starting from neutral: %s",
                error,
                exc_info=True,
            )
            return None
        self.last_sent = pose
        return pose

    def adopt(self, client: WSClient) -> None:
        """Send through `client` from now on, starting from the robot's present pose."""
        self._robot.client = client
        self._start_from_present_pose()

    def send(self, pose: FullBodyPose) -> None:
        """Send the pose the loop wants, or the next one on the way there.

        A send that fails is logged, and the next one starts from where the robot is.
        """
        head, antennas, yaw = self._next_towards(pose)
        head, yaw = within_body_range(head, yaw, last_sent=self.last_sent[2])
        try:
            self._robot.set_target(head=head, antennas=antennas, body_yaw=yaw)
        except Exception as error:  # isolation boundary: a lost link must not end the movement loop
            logger.debug("the failed send's traceback", exc_info=True)
            self._start_from_present_pose()
            self._tell_send_failed(error)
        else:
            self.last_sent = clone_full_body_pose((head, antennas, yaw))

    def _next_towards(self, target: FullBodyPose) -> FullBodyPose:
        """Return `target`, or one step of the way to it while he is catching up."""
        if not self._is_catching_up:
            return target
        head, antennas, yaw = self.last_sent
        share = catch_up_share(self.last_sent, target)
        if share >= 1.0:
            self._is_catching_up = False
            return target
        return (
            linear_pose_interpolation(head, target[0], share, yaw_as_scalar=True),
            (
                antennas[0] + (target[1][0] - antennas[0]) * share,
                antennas[1] + (target[1][1] - antennas[1]) * share,
            ),
            yaw + (target[2] - yaw) * share,
        )

    def _start_from_present_pose(self) -> None:
        """Have the next poses lead from where the robot is to the loop's own."""
        self._is_catching_up = True
        try:
            self.last_sent = self._present_pose()
        except Exception as error:  # isolation boundary: a bad read must not end the movement loop
            logger.debug(
                "Could not read the robot's pose; catching up from the last one sent: %s",
                error,
                exc_info=True,
            )

    def _present_pose(self) -> FullBodyPose:
        """Return the pose the robot last reported.

        Raises:
            ValueError: The head pose is not a 4x4 matrix.
            AssertionError: The robot has reported none (the SDK's error).
        """
        head = np.asarray(self._robot.get_current_head_pose(), dtype=np.float64)
        head_joints, antennas = self._robot.get_current_joint_positions()
        if head.shape != (4, 4):
            raise ValueError(f"head pose shape {head.shape}")
        body_yaw = head_joints[0]
        return clone_full_body_pose((head, (antennas[0], antennas[1]), body_yaw))

    def _tell_send_failed(self, error: Exception) -> None:
        """Log a failed send, at most one line in SEND_ERROR_LOG_SECONDS."""
        now = self._now()
        if now - self._error_logged_at < SEND_ERROR_LOG_SECONDS:
            self._errors_not_logged += 1
            return
        repeats = f" (suppressed {self._errors_not_logged} repeats)"
        logger.error(
            "Failed to set robot target: %s%s", error, repeats if self._errors_not_logged else ""
        )
        self._errors_not_logged = 0
        self._error_logged_at = now


def catch_up_share(start: FullBodyPose, target: FullBodyPose) -> float:
    """Return how much of the way from `start` to `target` one send may go, 1.0 for all of it.

    Every part goes the same share, set by the part with the most sends to go at its speed, so the
    head stays between the two poses on its body all the way.
    """
    head_distance, head_turn, _ = distance_between_poses(start[0], target[0])
    antenna_distance = max(abs(target[1][0] - start[1][0]), abs(target[1][1] - start[1][1]))
    seconds = max(
        abs(target[2] - start[2]) / facing.TURN_SPEED,
        head_distance / EASE_HEAD_SPEED,
        head_turn / EASE_HEAD_TURN_SPEED,
        antenna_distance / EASE_ANTENNA_SPEED,
    )
    return 1.0 / max(1.0, float(seconds) * CONTROL_LOOP_FREQUENCY_HZ)


def within_body_range(
    head: NDArray[np.float64], body_yaw: float, *, last_sent: float | None = None
) -> tuple[NDArray[np.float64], float]:
    """Return the head and body yaw with the body held inside its limits.

    The head turns back by as much as the body does, so a move keeps its shape. A body already past
    a limit steps inward from there, whatever is asked, so that it never jumps.

    Args:
        head: The head pose wanted, in the world frame.
        body_yaw: The body yaw wanted, radians.
        last_sent: The body yaw last sent, radians.
    """
    allowed = min(max(float(body_yaw), BODY_YAW_LOW), BODY_YAW_HIGH)
    if last_sent is not None and last_sent > BODY_YAW_HIGH:
        allowed = max(allowed, last_sent - BODY_INWARD_STEP)
    elif last_sent is not None and last_sent < BODY_YAW_LOW:
        allowed = min(allowed, last_sent + BODY_INWARD_STEP)
    if allowed == body_yaw:
        return head, body_yaw
    return turned(np.asarray(head, dtype=np.float64), allowed - float(body_yaw)), allowed
