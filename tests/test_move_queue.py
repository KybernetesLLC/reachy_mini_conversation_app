"""What plays now and next: holds, moves over them, breathing between them, and watched moves."""

from __future__ import annotations

import math
import threading

import numpy as np
import pytest
from reachy_mini.motion.move import Move
from reachy_mini.utils import create_head_pose

from movement_support import ATTENTIVE, LEVEL, FixedClock, StandInRobot, facing_pose, yaw_of
from reachy_mini_conversation_app.movement.breathing import BreathingMove
from reachy_mini_conversation_app.movement.full_body_pose import FullBodyPose
from reachy_mini_conversation_app.movement.move_queue import (
    IDLE_SECONDS_BEFORE_BREATHING,
    HoldRequest,
    MoveQueue,
)
from reachy_mini_conversation_app.movement.queued_moves import GotoQueueMove, HoldPoseMove

T0 = 100.0  # the fixed clock's start
IDLE = T0 + IDLE_SECONDS_BEFORE_BREATHING + 1.0


def _moves(pose: FullBodyPose = LEVEL) -> MoveQueue:
    """Return an empty queue for a robot found at `pose`."""
    moves = MoveQueue(StandInRobot(pose), FixedClock())
    moves.start_at(pose)
    return moves


def _advance(moves: MoveQueue, now: float, sent: FullBodyPose = LEVEL) -> None:
    moves.advance(now, sent=sent, is_listening=False)


def _attentive(body_yaw: float | None = 0.2) -> HoldRequest:
    return HoldRequest(ATTENTIVE, (-0.4, 0.4), 0.8, body_yaw)


def _holding() -> MoveQueue:
    """Return a queue that holds the attentive pose since T0."""
    moves = _moves()
    moves.hold(_attentive(), start=LEVEL)
    _advance(moves, T0)
    assert isinstance(moves.current, HoldPoseMove)
    return moves


def _breathing() -> MoveQueue:
    """Return a queue whose breathing plays since IDLE."""
    moves = _moves()
    _advance(moves, IDLE)
    _advance(moves, IDLE)
    assert isinstance(moves.current, BreathingMove)
    return moves


def _head_right() -> GotoQueueMove:
    """Return a one-second turn of the head to the right."""
    return GotoQueueMove(create_head_pose(0, 0, 0, 0, 0, -30, degrees=True), duration=1.0)


# Holds


def test_hold_blocks_breathing_and_release_lets_it_resume() -> None:
    moves = _holding()
    _advance(moves, IDLE + 5.0)
    assert isinstance(moves.current, HoldPoseMove)

    assert moves.release()
    assert moves.current is None

    _advance(moves, IDLE)
    _advance(moves, IDLE)
    assert isinstance(moves.current, BreathingMove)


def test_release_hold_is_a_no_op_when_nothing_is_held() -> None:
    moves = _breathing()
    breathing = moves.current

    assert not moves.release()

    assert moves.current is breathing


def test_hold_pose_seeds_from_last_commanded_pose_and_replaces_a_previous_hold() -> None:
    moves = _holding()
    part_way = facing_pose(4, antenna=0.08)
    head = create_head_pose(0, 0, 0, 0, -5, 0, degrees=True)

    moves.hold(HoldRequest(head, (-0.1, 0.1), 1.0), start=part_way)
    _advance(moves, T0 + 0.5)

    second = moves.current
    assert isinstance(second, HoldPoseMove)
    assert second.start is part_way
    assert second.target[0] is head
    _advance(moves, T0 + 60.0)
    assert moves.current is second


def test_a_hold_keeps_the_body_yaw_unless_given_one() -> None:
    moves = _moves()
    for asked, held in ((None, 0.4), (0.1, 0.1)):
        moves.hold(_attentive(asked), start=(LEVEL[0], (0.0, 0.0), 0.4))
        _advance(moves, T0)
        assert isinstance(moves.current, HoldPoseMove)
        assert moves.current.target[2] == pytest.approx(held)


def test_is_holding_reports_current_or_queued_hold() -> None:
    moves = _moves()
    assert not moves.is_holding()

    moves.hold(_attentive(), start=LEVEL)
    assert moves.is_holding()
    _advance(moves, T0)
    assert moves.is_holding()

    moves.release()
    assert not moves.is_holding()


def test_a_gaze_hold_never_cuts_a_playing_move() -> None:
    gaze = HoldRequest(create_head_pose(0, 0, 0, 0, 0, 12), (0.2, -0.2), 0.3, only_over_a_hold=True)
    moves = _holding()
    moves.hold(gaze, start=LEVEL)
    _advance(moves, T0)
    assert isinstance(moves.current, HoldPoseMove)
    assert moves.current.target[0] is gaze.head

    turn = _head_right()
    moves.add(turn)
    _advance(moves, T0)
    moves.hold(gaze, start=LEVEL)
    _advance(moves, T0 + 0.1)
    assert moves.current is turn


# Moves over a hold


def test_a_queued_move_runs_while_a_pose_is_held_and_the_hold_comes_back() -> None:
    moves = _holding()
    turn = _head_right()
    moves.add(turn)
    _advance(moves, T0 + 0.2)
    assert moves.current is turn
    assert moves.is_holding()  # set aside, not dropped

    _advance(moves, T0 + 1.3)

    back = moves.current
    assert isinstance(back, HoldPoseMove)
    assert back.target[0] is ATTENTIVE
    assert back.target[1:] == ((-0.4, 0.4), 0.2)


def test_a_new_hold_or_a_release_replaces_the_one_set_aside() -> None:
    moves = _holding()
    moves.add(_head_right())
    _advance(moves, T0 + 0.2)
    moves.release()
    _advance(moves, T0 + 0.25)
    assert not moves.is_holding()

    moves = _holding()
    moves.add(_head_right())
    _advance(moves, T0 + 0.2)
    moves.hold(_attentive(0.7), start=LEVEL)
    _advance(moves, T0 + 1.3)
    assert isinstance(moves.current, HoldPoseMove)
    assert moves.current.target[2] == 0.7


def test_a_sequence_sets_the_hold_aside_and_the_hold_comes_back() -> None:
    moves = _holding()
    hold = moves.current
    moves.add_sequence([(LEVEL[0], (0.0, 0.2), 0.0, 0.4, 0.0)], start=LEVEL)

    _advance(moves, T0 + 0.5)
    assert not isinstance(moves.current, HoldPoseMove)
    _advance(moves, T0 + 2.0)

    assert isinstance(moves.current, HoldPoseMove)
    assert moves.current is not hold


def test_a_sequence_frame_without_a_body_yaw_keeps_the_starting_yaw() -> None:
    moves = _moves()
    moves.add_sequence([(LEVEL[0], (0.0, 0.0), None, 0.2, 0.0)], start=facing_pose(20))
    _advance(moves, T0)
    assert moves.pose_at(T0 + 0.2)[2] == pytest.approx(math.radians(20))


def test_handle_command_queue_and_clear() -> None:
    moves = _moves()
    first, second = _head_right(), _head_right()
    moves.add(first)
    moves.add("not-a-move")
    moves.add(second)

    _advance(moves, T0)
    assert moves.current is first
    _advance(moves, T0 + 1.1)
    assert moves.current is second
    moves.add(first)
    moves.clear()
    _advance(moves, T0 + 1.2)
    assert moves.current is None


# The pose of a move


class _FrontFacingMove(Move):
    """A recorded move as the library holds one: about a body facing front."""

    relative_to_body = True

    @property
    def duration(self) -> float:
        return 1.0

    def evaluate(self, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        return ATTENTIVE, np.array([0.3, -0.3]), 0.1 * t


def test_a_recorded_move_turns_with_the_body_it_starts_on() -> None:
    moves = _moves((create_head_pose(0, 0, 0, 0, 0, 0.7, degrees=False), (0.0, 0.0), 0.7))
    moves.add(_FrontFacingMove())
    _advance(moves, T0)

    head, _, yaw = moves.pose_at(T0 + 0.5)

    assert yaw == pytest.approx(0.75)
    assert yaw_of(head) == pytest.approx(0.7)


class _NoYawMove(_FrontFacingMove):
    """A move that leaves the body alone."""

    relative_to_body = False

    def evaluate(self, t: float) -> tuple[np.ndarray, np.ndarray, None]:  # type: ignore[override]
        return LEVEL[0], np.array([t, 0.0]), None


def test_a_move_without_a_body_yaw_keeps_the_last_one() -> None:
    moves = _moves(facing_pose(20))
    moves.add(_NoYawMove())
    _advance(moves, T0)
    assert moves.pose_at(T0)[2] == pytest.approx(math.radians(20))


# Breathing


def test_breathing_starts_from_the_robots_present_body_yaw() -> None:
    moves = _moves(facing_pose(30))
    _advance(moves, IDLE)
    _advance(moves, IDLE)
    assert isinstance(moves.current, BreathingMove)
    assert moves.current.start_body_yaw == pytest.approx(math.radians(30))


def test_idle_breathing_out_of_the_fold_takes_its_time() -> None:
    folded = create_head_pose(
        x=-0.021, y=0, z=-0.044, roll=0, pitch=0.426, yaw=0, degrees=False, mm=False
    )
    moves = _moves((folded, (-3.05, 3.05), 0.0))
    _advance(moves, IDLE)
    _advance(moves, IDLE)
    assert isinstance(moves.current, BreathingMove)
    assert moves.current.ease_seconds > 2.0


def test_breathing_waits_while_he_listens_and_gives_way_to_a_move() -> None:
    moves = _moves()
    for _ in range(2):
        moves.advance(IDLE, sent=LEVEL, is_listening=True)
    assert moves.current is None

    moves = _breathing()
    turn = _head_right()
    moves.add(turn)
    _advance(moves, IDLE + 1.0)
    _advance(moves, IDLE + 1.1)
    assert moves.current is turn


def test_breathing_that_cannot_read_the_robot_starts_once_it_can() -> None:
    robot = StandInRobot()
    moves = MoveQueue(robot, FixedClock())
    robot.is_readable = False
    _advance(moves, IDLE)
    _advance(moves, IDLE)
    assert moves.current is None

    robot.is_readable = True
    _advance(moves, IDLE)
    _advance(moves, IDLE)
    assert isinstance(moves.current, BreathingMove)


def test_an_idle_turn_turns_the_breathing_body() -> None:
    moves = _breathing()
    moves.turn_body(0.6, 2.0, IDLE + 1.0)
    assert moves.pose_at(IDLE + 3.0)[2] == pytest.approx(0.6)


def test_a_turn_before_breathing_starts_waits_for_it() -> None:
    moves = _moves()
    moves.turn_body(0.6, 2.0, T0)
    _advance(moves, IDLE)
    _advance(moves, IDLE)
    assert moves.pose_at(IDLE + 2.0)[2] == pytest.approx(0.6)


def _feel(move: Move | None) -> tuple[float, float, float]:
    assert isinstance(move, BreathingMove)
    return move.rate_scale, move.depth_scale, move.pitch_offset


def test_manager_hands_the_breathing_feel_to_the_current_and_to_a_new_breathing_move() -> None:
    moves = _breathing()
    moves.set_breathing((1.1, 0.9, 0.02))
    assert _feel(moves.current) == (1.1, 0.9, 0.02)

    moves.add(_head_right())
    for now in (IDLE + 1.0, IDLE + 1.1, IDLE + 2.2, IDLE + 2.3):
        _advance(moves, now)
    assert _feel(moves.current) == (1.1, 0.9, 0.02)


def test_a_breathing_move_the_manager_starts_takes_the_stored_feel() -> None:
    moves = _moves()
    moves.set_breathing((0.8, 1.2, -0.03))
    _advance(moves, IDLE)
    _advance(moves, IDLE)
    assert _feel(moves.current) == (0.8, 1.2, -0.03)


def test_a_set_that_lands_after_a_breathing_move_is_queued_still_reaches_it() -> None:
    moves = _moves()
    _advance(moves, IDLE)  # queues the breathing
    moves.set_breathing((0.8, 1.2, 0.04))
    _advance(moves, IDLE)
    assert _feel(moves.current) == (0.8, 1.2, 0.04)


@pytest.mark.parametrize("bad", [(math.nan, 1.0, 0.0), (1.0, math.inf, 0.0), (1.0, 1.0, math.nan)])
def test_set_breathing_ignores_a_non_finite_value(bad: tuple[float, float, float]) -> None:
    moves = _moves()
    moves.set_breathing((1.1, 0.9, 0.02))
    moves.set_breathing(bad)
    assert moves.breathing_feel == (1.1, 0.9, 0.02)


# Watched moves


def test_a_watched_move_is_released_once_it_has_played() -> None:
    moves, done = _moves(), threading.Event()
    moves.add_watched(_head_right(), done)
    for now in (T0, T0 + 0.5):
        _advance(moves, now)
        assert not done.is_set()
    _advance(moves, T0 + 1.1)
    assert done.is_set()


def test_a_watched_move_a_hold_drops_is_released() -> None:
    moves, done = _moves(), threading.Event()
    moves.add_watched(_head_right(), done)
    moves.hold(_attentive(), start=LEVEL)
    _advance(moves, T0)
    assert done.is_set()
