"""What is sent to the robot: the body's limits, and the way back after a lost link."""

from __future__ import annotations

import logging
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from reachy_companion.perception import facing
from reachy_mini.utils import create_head_pose

from movement_support import FixedClock, StandInRobot, assert_no_jump, facing_pose, yaw_of
from reachy_mini_conversation_app.movement import robot_output
from reachy_mini_conversation_app.movement.robot_output import (
    BODY_INWARD_STEP,
    RobotOutput,
    within_body_range,
)


def _output(robot: StandInRobot, clock: FixedClock | None = None) -> RobotOutput:
    return RobotOutput(robot, clock or FixedClock())  # type: ignore[arg-type]


# The body's limits


def test_a_body_yaw_past_the_limits_is_held_there_and_the_head_turns_back_with_it() -> None:
    left = create_head_pose(0, 0, 0, 0, 0, 167)
    head, yaw = within_body_range(left, math.radians(167))
    assert math.degrees(yaw) == pytest.approx(106.0)
    assert math.degrees(yaw_of(head)) == pytest.approx(106.0)

    right = create_head_pose(0, 0, 0, 0, 0, -158)
    head, yaw = within_body_range(right, math.radians(-160))
    assert math.degrees(yaw) == pytest.approx(-115.0)
    assert math.degrees(yaw_of(head)) == pytest.approx(-113.0)  # 2 off the body, as asked

    head, yaw = within_body_range(right, 1.0)
    assert yaw == 1.0
    assert head is right


def test_the_body_limits_follow_the_companions_facing_settings() -> None:
    assert math.radians(facing.TURN_LEFT_DEG) == robot_output.BODY_YAW_HIGH
    assert -math.radians(facing.TURN_RIGHT_DEG) == robot_output.BODY_YAW_LOW


@pytest.mark.parametrize("start, limit", [(140.0, 106.0), (-150.0, -115.0)])
def test_a_body_already_past_the_limit_steps_inward_without_a_jump(
    start: float, limit: float
) -> None:
    held = facing_pose(start)
    robot = StandInRobot(held)
    output = _output(robot)
    output.read_start_pose()

    for _ in range(int(abs(start - limit) / math.degrees(BODY_INWARD_STEP)) + 5):
        output.send(held)

    body_steps = np.abs(np.diff([yaw for _, _, yaw in robot.poses]))
    head_steps = np.abs(np.diff([yaw_of(head) for head, _, _ in robot.poses]))
    assert body_steps.max() <= BODY_INWARD_STEP + 1e-9
    assert head_steps.max() <= BODY_INWARD_STEP + 1e-9
    assert body_steps[0] == pytest.approx(BODY_INWARD_STEP)  # it moves at once
    assert math.degrees(robot.pose[2]) == pytest.approx(limit)
    assert math.degrees(yaw_of(robot.pose[0])) == pytest.approx(limit)


def test_a_body_inside_the_limits_follows_its_command_at_once() -> None:
    robot = StandInRobot(facing_pose(50))
    output = _output(robot)
    output.read_start_pose()

    output.send(facing_pose(90))

    assert robot.pose[2] == pytest.approx(math.radians(90))


# A lost link, and its return


def test_the_first_pose_on_a_new_link_is_beside_the_robots_own() -> None:
    robot = StandInRobot(facing_pose(6, antenna=0.3))
    output = _output(robot)
    client = object()

    output.adopt(client)  # type: ignore[arg-type]
    output.send(facing_pose(60))

    assert robot.client is client
    assert_no_jump(robot.poses)


def test_a_link_that_recovers_by_itself_brings_no_jump() -> None:
    robot = StandInRobot()
    output = _output(robot)
    target = facing_pose(40, antenna=1.0)
    robot.is_up = False
    for _ in range(3):
        output.send(target)
    robot.is_up = True

    for _ in range(300):
        output.send(target)

    assert_no_jump(robot.poses)
    assert robot.pose[2] == math.radians(40)
    assert robot.pose[1] == (1.0, -1.0)


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.tuples(st.floats(-110, 100), st.floats(-3, 3), st.booleans(), st.integers(1, 25)),
        min_size=1,
        max_size=8,
    )
)
def test_whatever_is_asked_while_catching_up_no_part_exceeds_its_speed(
    asked: list[tuple[float, float, bool, int]],
) -> None:
    robot = StandInRobot()
    output = _output(robot)
    for yaw_degrees, antenna, is_up, sends in asked:
        robot.is_up = is_up
        for _ in range(sends):
            if not output._is_catching_up:
                output.adopt(object())  # type: ignore[arg-type]
            output.send(facing_pose(yaw_degrees, antenna))

    assert_no_jump(robot.poses)


def test_a_new_link_without_a_readable_pose_does_not_end_the_control_loop() -> None:
    robot = StandInRobot()
    output = _output(robot)
    robot.is_readable = False

    output.adopt(object())  # type: ignore[arg-type]
    output.send(facing_pose(30))

    assert_no_jump(robot.poses)  # from the last pose sent


def test_a_send_that_keeps_failing_is_logged_once_a_second_with_the_count(
    caplog: pytest.LogCaptureFixture,
) -> None:
    robot, clock = StandInRobot(), FixedClock()
    output = _output(robot, clock)
    robot.is_up = False

    with caplog.at_level(logging.ERROR):
        for _ in range(6):
            output.send(facing_pose(0))
            clock.now += 0.25

    assert [record.getMessage() for record in caplog.records] == [
        "Failed to set robot target: Lost connection with the server.",
        "Failed to set robot target: Lost connection with the server. (suppressed 3 repeats)",
    ]
