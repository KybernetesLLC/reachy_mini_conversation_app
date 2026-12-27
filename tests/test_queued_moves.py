"""The moves made from poses: a held pose, a sequence of poses, one ease to a pose."""

from __future__ import annotations

import math

import numpy as np
import pytest
from reachy_mini.kinematics import AnalyticalKinematics
from reachy_mini.utils import create_head_pose

from movement_support import LEVEL, pitched
from reachy_mini_conversation_app.movement.full_body_pose import turned
from reachy_mini_conversation_app.movement.queued_moves import (
    GotoQueueMove,
    HoldPoseMove,
    PoseSequenceMove,
)

ATTENTIVE_PITCH_DEGREES = math.degrees(-0.10)
# Real holds that swung the world head by over 180 degrees (body from, body to, head from, head to,
# pitch from, pitch to, seconds; degrees, the pitch an offset on the attentive pose's). Blended in
# the world frame, each left the neck's reach for 6 to 9 s.
WIDE_HOLDS = [
    pytest.param(-129.6, 160, -55, 16, -20, -14, 14.48, id="right-to-left"),
    pytest.param(-129.6, 160, 55, 16, -14, -14, 14.48, id="right-to-left-head-at-plus-55"),
    pytest.param(151, -160, 42, 0, -20, -20, 15.55, id="left-to-right"),
    pytest.param(-132.8, 160, -51, 0, -24, -17, 14.64, id="right-to-left-head-at-minus-51"),
    pytest.param(-126, 0, -55, 0, 0, 0, 6.3, id="right-to-front"),
]


def test_hold_pose_move_interpolates_then_holds_exactly() -> None:
    target = (create_head_pose(0, 0, 0.02, 0, 10, 0, degrees=True), (0.2, -0.2), 0.0)
    move = HoldPoseMove(target, (LEVEL[0], (0.0, 0.0), 0.3), 2.0)
    assert move.duration == math.inf

    head, antennas, yaw = move.evaluate(0.0)
    # The start goes through the body's frame and back, so it is exact only to rounding.
    np.testing.assert_allclose(head, LEVEL[0], atol=1e-12)
    np.testing.assert_array_equal(antennas, [0.0, 0.0])
    assert yaw == 0.3
    assert move.evaluate(1.0)[2] == pytest.approx(0.15)
    for t in (2.0, 62.0):
        head, antennas, yaw = move.evaluate(t)
        np.testing.assert_array_equal(head, target[0])
        np.testing.assert_array_equal(antennas, [0.2, -0.2])
        assert yaw == 0.0


@pytest.mark.parametrize("body0,body1,head0,head1,pitch0,pitch1,seconds", WIDE_HOLDS)
def test_a_logged_hold_solves_at_every_step(
    body0: float,
    body1: float,
    head0: float,
    head1: float,
    pitch0: float,
    pitch1: float,
    seconds: float,
) -> None:
    def head(yaw: float, pitch: float) -> np.ndarray:
        return create_head_pose(0, 0, 0, 0, ATTENTIVE_PITCH_DEGREES + pitch, yaw, degrees=True)

    move = HoldPoseMove(
        (head(body1 + head1, pitch1), (0.0, 0.0), math.radians(body1)),
        (head(body0 + head0, pitch0), (0.0, 0.0), math.radians(body0)),
        seconds,
    )
    kinematics = AnalyticalKinematics(automatic_body_yaw=False)

    unsolved = []
    for step in range(int(seconds * 100) + 1):
        head_now, _, yaw = move.evaluate(step / 100)
        if np.any(np.isnan(kinematics.ik(head_now, body_yaw=yaw))):
            unsolved.append(step / 100)

    assert not unsolved, f"{len(unsolved)} steps unsolved, from {unsolved[0]} s to {unsolved[-1]} s"


def test_a_hold_turning_the_body_keeps_the_head_still_on_the_body() -> None:
    def on_body(yaw_degrees: float) -> np.ndarray:
        return turned(pitched(math.radians(-6)), math.radians(yaw_degrees))

    move = HoldPoseMove(
        (on_body(160), (0.0, 0.0), math.radians(160)),
        (on_body(-130), (0.0, 0.0), math.radians(-130)),
        10.0,
    )

    head, _, yaw = move.evaluate(5.0)

    assert yaw == pytest.approx(math.radians(15))
    np.testing.assert_allclose(head, on_body(15), atol=1e-9)


def test_a_pose_sequence_eases_to_each_frame_and_holds_it() -> None:
    move = PoseSequenceMove(
        [
            (pitched(0.03), (0.0, 0.2), 0.0, 0.8, 0.3),  # a dip, eased into and held
            (pitched(0.0), (0.0, 0.0), 0.0, 1.0, 0.0),  # and back
        ],
        start=LEVEL,
    )
    assert move.duration == pytest.approx(2.1)

    _, antennas, _ = move.evaluate(0.4)
    assert antennas[1] == pytest.approx(0.1)  # half way into the dip
    head, antennas, _ = move.evaluate(1.0)
    np.testing.assert_allclose(head, pitched(0.03), atol=1e-9)
    assert antennas[1] == pytest.approx(0.2)
    head, antennas, _ = move.evaluate(2.1)
    np.testing.assert_allclose(head, pitched(0.0), atol=1e-9)
    assert antennas[1] == pytest.approx(0.0)


def _goto() -> GotoQueueMove:
    return GotoQueueMove(
        create_head_pose(0, 0, 0, 0, 0, 40, degrees=True),
        target_antennas=(1.0, 1.0),
        start_antennas=(0.0, 0.0),
        target_body_yaw=10.0,
        start_body_yaw=0.0,
        duration=2.0,
    )


def test_goto_evaluate_at_start_returns_start_state() -> None:
    _, antennas, yaw = _goto().evaluate(0.0)
    np.testing.assert_allclose(antennas, [0.0, 0.0])
    assert yaw == 0.0


def test_goto_evaluate_midpoint_interpolates_linearly() -> None:
    _, antennas, yaw = _goto().evaluate(1.0)
    np.testing.assert_allclose(antennas, [0.5, 0.5])
    assert yaw == 5.0


def test_goto_evaluate_clamps_past_duration() -> None:
    _, antennas, yaw = _goto().evaluate(99.0)
    np.testing.assert_allclose(antennas, [1.0, 1.0])
    assert yaw == 10.0


def test_a_goto_that_cannot_be_computed_gives_its_target() -> None:
    target = create_head_pose(0, 0, 0, 0, 0, 40, degrees=True)
    move = GotoQueueMove(target, start_head_pose=np.zeros(2), target_antennas=(0.3, 0.4))

    head, antennas, _ = move.evaluate(0.5)

    np.testing.assert_array_equal(head, target)
    np.testing.assert_array_equal(antennas, [0.3, 0.4])
