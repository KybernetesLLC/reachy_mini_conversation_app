"""The movement loop: how a command reaches the pose sent, and how its parts work together."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

import numpy as np
import pytest

from movement_support import (
    ATTENTIVE,
    LEVEL,
    FixedClock,
    StandInRobot,
    assert_no_jump,
    facing_pose,
    run_steps,
)
from reachy_mini_conversation_app.movement.full_body_pose import FullBodyPose
from reachy_mini_conversation_app.movement.listening_antennas import EASE_BACK_SECONDS
from reachy_mini_conversation_app.movement.movement_loop import STEP_SECONDS, MovementManager
from reachy_mini_conversation_app.movement.queued_moves import GotoQueueMove


def _manager(pose: FullBodyPose = LEVEL) -> tuple[MovementManager, StandInRobot, FixedClock]:
    """Return a manager whose loop the test steps by hand, with its robot and clock."""
    robot, clock = StandInRobot(pose), FixedClock()
    manager = MovementManager(robot, clock=clock)  # type: ignore[arg-type]
    manager._start_from_the_robot()
    clock.now += 1.0
    return manager, robot, clock


def _wait_for(predicate: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


# Commands


def test_commands_run_only_on_the_loops_own_thread_and_in_order() -> None:
    robot = StandInRobot()
    manager = MovementManager(robot)  # type: ignore[arg-type]
    ran_on: list[tuple[int, threading.Thread]] = []
    for number in range(3):
        manager._commands.put(
            lambda number=number: ran_on.append((number, threading.current_thread()))
        )
    assert ran_on == []

    manager.start()
    loop_thread = manager._thread
    assert _wait_for(lambda: len(ran_on) == 3)
    manager.stop()

    assert ran_on == [(number, loop_thread) for number in range(3)]


def test_every_command_that_waits_counts_in_the_next_pose_and_one_pose_is_sent() -> None:
    manager, robot, clock = _manager()
    manager.hold_pose(ATTENTIVE, (1.0, 1.0), STEP_SECONDS / 2)
    manager.release_hold()
    manager.hold_pose(ATTENTIVE, (0.2, -0.2), STEP_SECONDS / 2)

    run_steps(manager, clock, 2 * STEP_SECONDS)

    assert len(robot.poses) == 1 + 2
    assert robot.pose[1] == (0.2, -0.2)


# Start and stop


def test_stop_can_skip_neutral_reset() -> None:
    robot = StandInRobot(facing_pose(30))
    manager = MovementManager(robot)  # type: ignore[arg-type]
    manager.start(hold_still=True)
    assert _wait_for(lambda: len(robot.poses) > 3)

    manager.stop()

    assert manager._thread is None
    assert manager._stop_event.is_set()  # the app's console reads it by this name
    assert robot.pose[2] == pytest.approx(math.radians(30))


def test_start_commands_the_robots_present_pose_not_neutral() -> None:
    pose = facing_pose(30, antenna=-0.1745)
    robot = StandInRobot(pose)
    manager = MovementManager(robot)  # type: ignore[arg-type]
    manager.start()
    assert _wait_for(lambda: len(robot.poses) > 1)
    manager.stop()

    _, antennas, yaw = robot.poses[1]
    assert yaw == pytest.approx(pose[2])
    assert antennas == pytest.approx(pose[1])


def test_a_still_start_holds_the_robots_present_pose_before_anything_moves() -> None:
    pose = facing_pose(20, antenna=-3.05)
    manager, robot, clock = _manager(pose)
    manager._hold_still()

    run_steps(manager, clock, 2.0)

    for head, antennas, yaw in robot.poses:
        np.testing.assert_allclose(head, pose[0], atol=1e-9)
        assert antennas == pytest.approx(pose[1])
        assert yaw == pytest.approx(pose[2])


# Listening


def test_hold_pose_antennas_bypass_the_listening_freeze() -> None:
    manager, robot, clock = _manager((LEVEL[0], (0.05, -0.05), 0.0))
    manager.set_listening(True)
    run_steps(manager, clock, 1.0)
    assert robot.pose[1] == (0.05, -0.05)

    manager.hold_pose(ATTENTIVE, (0.2, -0.2), 0.5)
    run_steps(manager, clock, 1.0)

    assert robot.pose[1] == (0.2, -0.2)
    assert manager._listening.is_listening


def test_release_hold_reseeds_the_listening_freeze_to_avoid_a_jump() -> None:
    manager, robot, clock = _manager((LEVEL[0], (0.05, -0.05), 0.0))
    manager.set_listening(True)
    manager.hold_pose(ATTENTIVE, (0.6, -0.6), 0.5)
    run_steps(manager, clock, 1.0)

    manager.release_hold()
    manager.queue_move(GotoQueueMove(ATTENTIVE, duration=10.0))  # it wants level antennas
    run_steps(manager, clock, 1.0)
    assert robot.pose[1] == (0.6, -0.6)  # where the hold left them, not where he froze them

    manager.set_listening(False)
    run_steps(manager, clock, EASE_BACK_SECONDS / 2)
    assert robot.pose[1] == pytest.approx((0.3, -0.3), abs=0.05)  # half way to level


def test_breathing_resumes_once_a_deferred_stop_applies() -> None:
    manager, robot, clock = _manager()
    manager.set_listening(True)
    manager.set_listening(False)  # inside the debounce

    run_steps(manager, clock, 10.0)

    assert not manager._listening.is_listening
    assert max(abs(antennas[0]) for _, antennas, _ in robot.poses) > math.radians(4)  # the sway


# A lost link


def test_a_new_link_is_put_in_place_by_the_loop_alone() -> None:
    manager, robot, clock = _manager()
    client = object()

    adopted = manager.adopt_client(client)  # type: ignore[arg-type]
    assert robot.client is None
    assert not adopted.is_set()
    run_steps(manager, clock, STEP_SECONDS)

    assert robot.client is client
    assert adopted.is_set()


def test_a_hold_or_a_listening_change_while_catching_up_brings_no_jump() -> None:
    manager, robot, clock = _manager()
    head, antennas, yaw = facing_pose(60, antenna=1.0)
    manager.hold_pose(head, antennas, 0.1, body_yaw=yaw)
    robot.is_up = False
    run_steps(manager, clock, 1.0)
    robot.is_up = True
    manager.adopt_client(object())  # type: ignore[arg-type]

    asked = {
        90: lambda: manager.hold_pose(head, antennas, 1.0, body_yaw=yaw),
        140: lambda: manager.set_listening(True),
        240: manager.release_hold,
    }
    run_steps(manager, clock, STEP_SECONDS)
    steps = 1
    while manager._output._is_catching_up:
        asked.get(steps, lambda: None)()
        run_steps(manager, clock, STEP_SECONDS)
        steps += 1
        assert steps < 900

    assert steps > min(asked)  # the first change came while he was still catching up
    assert_no_jump(robot.poses)


# What the app calls


def test_a_watched_move_is_over_when_the_loop_has_played_it() -> None:
    manager, _, clock = _manager()
    done = manager.queue_watched_move(GotoQueueMove(ATTENTIVE, duration=0.5))
    run_steps(manager, clock, 0.4)
    assert not done.is_set()
    run_steps(manager, clock, 0.3)
    assert done.is_set()


def test_an_idle_turn_and_a_breathing_feel_reach_him_through_the_queue() -> None:
    manager, robot, clock = _manager()
    run_steps(manager, clock, 1.0)
    manager.turn_idle_body(0.6, 1.0)
    manager.set_breathing(0.8, 1.2, 0.03)
    assert manager.breathing_feel == (1.0, 1.0, 0.0)

    run_steps(manager, clock, 1.2)

    assert manager.breathing_feel == (0.8, 1.2, 0.03)
    assert robot.pose[2] == pytest.approx(0.6)
