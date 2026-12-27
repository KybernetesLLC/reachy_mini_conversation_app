import os
import math
import time
import threading
from pathlib import Path
from unittest.mock import MagicMock
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app import moves, companion
from reachy_mini_conversation_app.moves import (
    HoldPoseMove,
    BreathingMove,
    MovementManager,
    PoseSequenceMove,
    LoopFrequencyStats,
    clone_full_body_pose,
)
from reachy_mini_conversation_app.dance_emotion_moves import GotoQueueMove


class _FakeMove:
    """Minimal non-emotion Move stub returning a fixed head pose."""

    def __init__(self, head: np.ndarray) -> None:
        self._head = head
        self.duration = 10.0

    def evaluate(self, t: float):
        return (self._head, np.array([0.0, 0.0]), 0.0)


def _wait_for(predicate: Callable[[], bool], timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def test_stop_can_skip_neutral_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sleep shutdown should stop the movement loop without undoing the sleep pose."""
    robot = MagicMock()
    manager = MovementManager(robot)
    started = threading.Event()

    def fake_working_loop() -> None:
        started.set()
        while not manager._stop_event.is_set():
            time.sleep(0.001)

    monkeypatch.setattr(manager, "working_loop", fake_working_loop)

    manager.start()
    assert started.wait(timeout=1.0)

    manager.stop(reset_to_neutral=False)

    assert manager._thread is None
    robot.goto_target.assert_not_called()


def test_clone_full_body_pose_is_a_deep_copy() -> None:
    """Cloning a pose must not alias the head-pose array of the original."""
    head = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
    original = (head, (1.0, 2.0), 3.0)
    clone = clone_full_body_pose(original)
    head[0, 0] = 999.0
    assert clone[0][0, 0] != 999.0
    assert clone[1] == (1.0, 2.0)
    assert clone[2] == 3.0


def test_loop_frequency_stats_reset_keeps_last_potential() -> None:
    """Reset clears accumulators but preserves last/potential frequency."""
    stats = LoopFrequencyStats(mean=5.0, m2=2.0, min_freq=1.0, count=10, last_freq=59.0, potential_freq=61.0)
    stats.reset()
    assert stats.mean == 0.0
    assert stats.m2 == 0.0
    assert stats.count == 0
    assert stats.min_freq == float("inf")
    assert stats.last_freq == 59.0
    assert stats.potential_freq == 61.0


def test_breathing_move_interpolates_then_breathes() -> None:
    """Phase 1 starts at the given antennas; phase 2 keeps body yaw neutral."""
    move = BreathingMove(
        interpolation_start_pose=create_head_pose(0, 0, 0, 0, 0, 0, degrees=True),
        interpolation_start_antennas=(0.3, -0.3),
        interpolation_duration=1.0,
    )
    head_start, antennas_start, body_yaw_start = move.evaluate(0.0)
    assert head_start is not None
    np.testing.assert_allclose(antennas_start, [0.3, -0.3])
    assert body_yaw_start == 0.0

    head_breathe, antennas_breathe, body_yaw_breathe = move.evaluate(5.0)
    assert head_breathe is not None
    assert antennas_breathe is not None and antennas_breathe.shape == (2,)
    assert body_yaw_breathe == 0.0


def test_hold_pose_move_interpolates_then_holds_exactly() -> None:
    """Hold reaches the target at `duration` and stays there indefinitely after, sway-free."""
    start_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
    target_pose = create_head_pose(0, 0, 0.02, 0, 10, 0, degrees=True)
    move = HoldPoseMove(
        target_head_pose=target_pose,
        target_antennas=(0.2, -0.2),
        interpolation_start_pose=start_pose,
        interpolation_start_antennas=(0.0, 0.0),
        interpolation_duration=2.0,
        interpolation_start_body_yaw=0.3,
    )
    assert move.duration == float("inf")

    head_start, antennas_start, body_yaw_start = move.evaluate(0.0)
    # The start passes through the body frame and back, so it is exact only to rounding.
    np.testing.assert_allclose(head_start, start_pose, atol=1e-12)
    np.testing.assert_array_equal(antennas_start, [0.0, 0.0])
    assert body_yaw_start == 0.3

    # Body yaw is not part of the RPC target, but it still interpolates
    # smoothly to neutral rather than snapping -- avoiding a jump if a hold
    # is commanded while the manager's last commanded pose had some body yaw.
    _, _, body_yaw_mid = move.evaluate(1.0)
    assert body_yaw_mid == pytest.approx(0.15)

    head_end, antennas_end, body_yaw_end = move.evaluate(2.0)
    np.testing.assert_array_equal(head_end, target_pose)
    np.testing.assert_array_equal(antennas_end, [0.2, -0.2])
    assert body_yaw_end == 0.0

    head_later, antennas_later, body_yaw_later = move.evaluate(62.0)
    np.testing.assert_array_equal(head_later, target_pose)
    np.testing.assert_array_equal(antennas_later, [0.2, -0.2])
    assert body_yaw_later == 0.0


# The logged holds of 2026-11-06 (body from, body to, head from, head to, pitch from, pitch to,
# seconds; degrees). The logged pitch is an offset on ATTENTIVE's -0.10 rad. The first four are the
# long swings and the fifth a requested turn; all left IK reach for 6-9 s in the world frame.
_ATTENTIVE_PITCH_DEG = math.degrees(-0.10)
_LOGGED_HOLDS = [
    pytest.param(-129.6, 160, -55, 16, -20, -14, 14.48, id="16:29:00"),
    pytest.param(-129.6, 160, 55, 16, -14, -14, 14.48, id="16:29:00-head-at-plus-55"),
    pytest.param(151, -160, 42, 0, -20, -20, 15.55, id="16:29:44"),
    pytest.param(-132.8, 160, -51, 0, -24, -17, 14.64, id="16:37:50"),
    pytest.param(-126, 0, -55, 0, 0, 0, 6.3, id="16:31:12"),
]


@pytest.mark.parametrize("body0,body1,head0,head1,pitch0,pitch1,seconds", _LOGGED_HOLDS)
def test_a_logged_hold_solves_at_every_step(
    body0: float, body1: float, head0: float, head1: float, pitch0: float, pitch1: float, seconds: float
) -> None:
    """Each 10 ms step of a hold changing the world head by over 180 degrees stays within IK reach."""
    from reachy_mini.kinematics import AnalyticalKinematics

    def pose(yaw: float, pitch: float) -> np.ndarray:
        return create_head_pose(0, 0, 0, 0, _ATTENTIVE_PITCH_DEG + pitch, yaw, degrees=True)

    move = HoldPoseMove(
        target_head_pose=pose(body1 + head1, pitch1),
        target_antennas=(0.0, 0.0),
        interpolation_start_pose=pose(body0 + head0, pitch0),
        interpolation_start_antennas=(0.0, 0.0),
        interpolation_duration=seconds,
        target_body_yaw=math.radians(body1),
        interpolation_start_body_yaw=math.radians(body0),
    )
    kinematics = AnalyticalKinematics(automatic_body_yaw=False)
    unsolved = []
    for step in range(int(seconds * 100) + 1):
        head, _, body_yaw = move.evaluate(step / 100)
        if np.any(np.isnan(kinematics.ik(head, body_yaw=body_yaw))):
            unsolved.append(step / 100)
    assert not unsolved, f"{len(unsolved)} steps unsolved, from {unsolved[0]} s to {unsolved[-1]} s"


def test_a_hold_turning_the_body_keeps_the_head_still_on_the_body() -> None:
    """With the head fixed relative to the body, the world head turns exactly with the body."""
    head = create_head_pose(0, 0, 0, 0, -6, 0, degrees=True)

    def turned(yaw: float) -> np.ndarray:
        return create_head_pose(0, 0, 0, 0, 0, yaw, degrees=True) @ head

    move = HoldPoseMove(
        target_head_pose=turned(160),
        target_antennas=(0.0, 0.0),
        interpolation_start_pose=turned(-130),
        interpolation_start_antennas=(0.0, 0.0),
        interpolation_duration=10.0,
        target_body_yaw=math.radians(160),
        interpolation_start_body_yaw=math.radians(-130),
    )
    mid, _, body_yaw = move.evaluate(5.0)
    assert body_yaw == pytest.approx(math.radians(15))
    np.testing.assert_allclose(mid, turned(15), atol=1e-9)


def test_hold_blocks_breathing_and_release_lets_it_resume() -> None:
    """A held pose blocks idle breathing; releasing it lets breathing resume after the delay.

    Drives the manager's own decision functions (_manage_move_queue /
    _manage_breathing) with a controllable clock rather than the worker
    thread, per the brief's fallback for a manager that only runs on its
    own thread.
    """
    robot = MagicMock()
    robot.get_current_joint_positions.return_value = ([0.0] * 6, [0.0, 0.0])
    robot.get_current_head_pose.return_value = np.eye(4)
    manager = MovementManager(robot)

    target_head_pose = create_head_pose(0, 0, 0, 0, 10, 0, degrees=True)
    t0 = manager._now()
    manager._handle_command("hold_pose", (target_head_pose, (0.2, -0.2), 1.0), t0)
    manager._manage_move_queue(t0)  # promote the queued hold to the current move
    assert isinstance(manager.state.current_move, HoldPoseMove)

    # Well past both the hold's own interpolation and the idle-inactivity delay:
    # breathing must not start while the hold is current.
    t_holding = t0 + manager.idle_inactivity_delay + 5.0
    manager._update_primary_motion(t_holding)
    assert isinstance(manager.state.current_move, HoldPoseMove)
    assert len(manager.move_queue) == 0
    _, antennas, _ = manager.state.current_move.evaluate(t_holding - t0)
    np.testing.assert_array_equal(antennas, [0.2, -0.2])

    # Positive control: releasing hands control back to idle behaviour, and
    # breathing starts once its own inactivity delay elapses from the release.
    manager._handle_command("release_hold", None, t_holding)
    assert manager.state.current_move is None
    assert len(manager.move_queue) == 0

    t_after_release = manager._now() + manager.idle_inactivity_delay + 1.0
    manager._update_primary_motion(t_after_release)
    assert len(manager.move_queue) == 1
    assert isinstance(manager.move_queue[0], BreathingMove)


def test_hold_pose_antennas_bypass_the_listening_freeze() -> None:
    """A held pose's own antennas win over a stuck listening freeze.

    _calculate_blended_antennas normally commands the frozen listening
    snapshot while _is_listening is True (see the positive control below).
    That freeze can outlive the session that set it -- nothing clears it on
    shutdown between speech_started and speech_stopped, and a same-window
    set_listening(False) is dropped by its own debounce -- so a hold must
    win over it directly rather than by depending on the flag ever clearing.
    """
    manager = MovementManager(MagicMock())
    manager._is_listening = True
    manager._listening_antennas = (0.05, -0.05)

    # Positive control: without a hold, listening still freezes antennas at
    # the snapshot, regardless of what the current move is commanding.
    frozen = manager._calculate_blended_antennas((0.3, -0.3))
    assert frozen == (0.05, -0.05)

    now = manager._now()
    target_head_pose = create_head_pose(0, 0, 0, 0, 10, 0, degrees=True)
    manager._handle_command("hold_pose", (target_head_pose, (0.2, -0.2), 1.0), now)
    manager._manage_move_queue(now)  # promote the queued hold to the current move
    assert isinstance(manager.state.current_move, HoldPoseMove)

    # Drive a tick well past the hold's own interpolation, with the listening
    # freeze still set: the commanded antennas must be the hold's target, not
    # the frozen snapshot.
    t_holding = now + 5.0
    manager._update_primary_motion(t_holding)
    _, antennas, _ = manager._get_primary_pose(t_holding)
    antennas_cmd = manager._calculate_blended_antennas((float(antennas[0]), float(antennas[1])))
    assert antennas_cmd == (0.2, -0.2)

    # Bypassing the freeze must not mutate listening state itself: it stays
    # truthful for whatever else reads it once the hold releases.
    assert manager._is_listening is True
    assert manager._listening_antennas == (0.05, -0.05)


def test_release_hold_reseeds_the_listening_freeze_to_avoid_a_jump() -> None:
    """Releasing a hold while still listening re-freezes at the hold's antennas, not a stale snapshot.

    Without the reseed, the freeze's own snapshot predates the hold (the hold
    bypasses it entirely -- see test_hold_pose_antennas_bypass_the_listening_freeze
    above) and falling through to it unchanged would snap the antennas back
    to a stale pre-hold position in one tick, violating moves.py's own
    "avoid jumps at all times" invariant.
    """
    manager = MovementManager(MagicMock())
    manager._is_listening = True
    manager._listening_antennas = (0.05, -0.05)  # stale, pre-hold snapshot

    now = manager._now()
    target_head_pose = create_head_pose(0, 0, 0, 0, 10, 0, degrees=True)
    manager._handle_command("hold_pose", (target_head_pose, (0.2, -0.2), 1.0), now)
    manager._manage_move_queue(now)  # promote the queued hold to the current move
    assert isinstance(manager.state.current_move, HoldPoseMove)

    # Tick past the hold's own interpolation: the bypass (see the test above)
    # commands the hold's target, and _issue_control_command records it as
    # the last-commanded pose, exactly as working_loop's real per-tick order
    # would.
    t_holding = now + 5.0
    manager._update_primary_motion(t_holding)
    head, antennas, body_yaw = manager._get_primary_pose(t_holding)
    antennas_cmd = manager._calculate_blended_antennas((float(antennas[0]), float(antennas[1])))
    assert antennas_cmd == (0.2, -0.2)
    manager._issue_control_command(head, antennas_cmd, body_yaw)

    # Release while still listening.
    manager._handle_command("release_hold", None, t_holding)
    assert manager.state.current_move is None
    assert manager._is_listening is True  # release does not clear the flag itself

    # One more tick, still listening: no jump -- the freeze now holds the
    # hold's own last-commanded antennas, not the stale (0.05, -0.05)
    # snapshot from before the hold. Whatever the next move/idle target
    # would be (here a plausible neutral) is irrelevant while listening.
    next_target = (-0.1745, 0.1745)
    antennas_after_release = manager._calculate_blended_antennas(next_target)
    assert antennas_after_release == (0.2, -0.2)

    # Clearing listening lets the existing blend run, gradually, from the
    # true (re-seeded) position toward the next target -- not a further jump
    # in either direction. _last_listening_blend_time/_antenna_unfreeze_blend
    # are set directly (bypassing set_listening's own real-time debounce) so
    # the elapsed blend time is deterministic rather than dependent on how
    # fast this test happens to run.
    manager._is_listening = False
    manager._last_listening_blend_time = manager._now() - (manager._antenna_blend_duration / 2)
    antennas_mid_blend = manager._calculate_blended_antennas(next_target)
    assert antennas_mid_blend != antennas_after_release
    assert antennas_mid_blend != next_target
    assert -0.1745 < antennas_mid_blend[0] < 0.2
    assert -0.2 < antennas_mid_blend[1] < 0.1745


def test_release_hold_is_a_no_op_when_nothing_is_held() -> None:
    """Releasing with no hold current leaves any other current move untouched."""
    manager = MovementManager(MagicMock())
    now = manager._now()
    breathing_move = BreathingMove(
        interpolation_start_pose=create_head_pose(0, 0, 0, 0, 0, 0, degrees=True),
        interpolation_start_antennas=(0.0, 0.0),
    )
    manager.state.current_move = breathing_move
    manager.state.move_start_time = now
    manager._breathing_active = True

    manager._handle_command("release_hold", None, now)

    assert manager.state.current_move is breathing_move
    assert manager._breathing_active is True


def test_hold_pose_seeds_from_last_commanded_pose_and_replaces_a_previous_hold() -> None:
    """A second hold interpolates from wherever the manager last commanded, not the first target."""
    manager = MovementManager(MagicMock())
    now = manager._now()

    first_target = create_head_pose(0, 0, 0, 0, 10, 0, degrees=True)
    manager._handle_command("hold_pose", (first_target, (0.2, -0.2), 1.0), now)
    manager._manage_move_queue(now)  # promote the queued hold to the current move
    first_hold = manager.state.current_move
    assert isinstance(first_hold, HoldPoseMove)

    # Simulate the control loop having commanded the pose partway through the hold,
    # including a non-zero body yaw (e.g. left over from a dance move).
    commanded_head = create_head_pose(0, 0, 0, 0, 4, 0, degrees=True)
    manager._last_commanded_pose = (commanded_head, (0.08, -0.08), 0.3)

    second_target = create_head_pose(0, 0, 0, 0, -5, 0, degrees=True)
    manager._handle_command("hold_pose", (second_target, (-0.1, 0.1), 1.0), now + 0.5)
    manager._manage_move_queue(now + 0.5)

    assert manager.state.current_move is not first_hold
    second_hold = manager.state.current_move
    assert isinstance(second_hold, HoldPoseMove)
    assert len(manager.move_queue) == 0
    np.testing.assert_array_equal(second_hold.interpolation_start_pose, commanded_head)
    np.testing.assert_array_equal(second_hold.interpolation_start_antennas, [0.08, -0.08])
    assert second_hold.interpolation_start_body_yaw == 0.3
    # The companion (decision 026): a hold given no body yaw keeps the last one.
    assert second_hold.target_body_yaw == 0.3
    np.testing.assert_array_equal(second_hold.target_head_pose, second_target)


def test_is_holding_reports_current_or_queued_hold() -> None:
    """is_holding is true for a current hold, false once released, with no other move disturbed."""
    manager = MovementManager(MagicMock())
    assert manager.is_holding() is False

    now = manager._now()
    target = create_head_pose(0, 0, 0, 0, 10, 0, degrees=True)
    manager._handle_command("hold_pose", (target, (0.2, -0.2), 1.0), now)
    assert manager.is_holding() is True

    manager._handle_command("release_hold", None, now)
    assert manager.is_holding() is False


def test_handle_command_queue_and_clear() -> None:
    """queue_move appends real moves, ignores bad payloads, and clear empties the queue."""
    manager = MovementManager(MagicMock())
    now = manager._now()
    move = GotoQueueMove(target_head_pose=create_head_pose(0, 0, 0, 0, 0, 0, degrees=True))

    manager._handle_command("queue_move", move, now)
    assert list(manager.move_queue) == [move]

    manager._handle_command("queue_move", "not-a-move", now)
    assert list(manager.move_queue) == [move]

    manager._handle_command("clear_queue", None, now)
    assert len(manager.move_queue) == 0
    assert manager.state.current_move is None


def _move() -> BreathingMove:
    return BreathingMove(
        interpolation_start_pose=np.eye(4),
        interpolation_start_antennas=[-0.1745, 0.1745],
        interpolation_duration=1.0,
    )


def test_the_idle_sway_is_calm_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Breathing move uses calm defaults when environment variables are unset."""
    for name in ("REACHY_BREATHING_ANTENNA_DEG", "REACHY_BREATHING_ANTENNA_HZ", "REACHY_BREATHING_Z_MM"):
        monkeypatch.delenv(name, raising=False)
    move = _move()
    assert move.antenna_sway_amplitude == pytest.approx(math.radians(5.0))
    assert move.antenna_frequency == pytest.approx(0.25)
    assert move.breathing_z_amplitude == pytest.approx(0.003)


def test_the_sway_can_be_tuned_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Breathing move reads tuning parameters from environment variables."""
    monkeypatch.setenv("REACHY_BREATHING_ANTENNA_DEG", "8")
    monkeypatch.setenv("REACHY_BREATHING_ANTENNA_HZ", "0.2")
    monkeypatch.setenv("REACHY_BREATHING_Z_MM", "0")
    move = _move()
    assert move.antenna_sway_amplitude == pytest.approx(math.radians(8.0))
    assert move.antenna_frequency == pytest.approx(0.2)
    assert move.breathing_z_amplitude == 0.0


@pytest.mark.parametrize("bad", ["", "lots", "-3", "nan", "inf"])
def test_a_bad_value_falls_back_to_the_default(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    """Invalid environment values (empty, non-numeric, negative, non-finite) fall back to defaults."""
    monkeypatch.setenv("REACHY_BREATHING_ANTENNA_DEG", bad)
    assert _move().antenna_sway_amplitude == pytest.approx(math.radians(5.0))


# --- the companion's facing (decision 026) ------------------------------------

from scipy.spatial.transform import Rotation as R  # noqa: E402


def _yaw_of(pose: np.ndarray) -> float:
    return float(R.from_matrix(pose[:3, :3]).as_euler("xyz")[2])


def test_breathing_holds_the_body_where_it_began() -> None:
    """Breathing keeps the body yaw it began with, and the head faces that way.

    The companion (decision 026): breathing used to return body yaw 0, a
    snap back to straight ahead.
    """
    move = BreathingMove(
        interpolation_start_pose=create_head_pose(0, 0, 0, 0, 0, 0.4, degrees=False),
        interpolation_start_antennas=(-0.1745, 0.1745),
        body_yaw=0.4,
    )
    head0, _, yaw0 = move.evaluate(0.0)
    np.testing.assert_allclose(head0, create_head_pose(0, 0, 0, 0, 0, 0.4, degrees=False), atol=1e-9)
    assert yaw0 == pytest.approx(0.4)
    head5, _, yaw5 = move.evaluate(5.0)
    assert yaw5 == pytest.approx(0.4)
    assert _yaw_of(head5) == pytest.approx(0.4)


def test_a_turn_while_breathing_is_min_jerk_and_ends_on_target() -> None:
    """A turn eases in and out, and the body stays at the target afterwards."""
    move = BreathingMove(
        interpolation_start_pose=create_head_pose(0, 0, 0, 0, 0, 0, degrees=True),
        interpolation_start_antennas=(-0.1745, 0.1745),
    )
    move.turn_body(0.6, 2.0, 3.0)
    assert move.evaluate(3.0)[2] == pytest.approx(0.0)
    assert move.evaluate(3.2)[2] < 0.6 * 0.1  # slower than a straight line at the start
    assert move.evaluate(4.0)[2] == pytest.approx(0.3)  # min-jerk is half way at half time
    assert move.evaluate(5.0)[2] == pytest.approx(0.6)
    head, _, yaw = move.evaluate(60.0)
    assert yaw == pytest.approx(0.6) and _yaw_of(head) == pytest.approx(0.6)


def test_a_new_turn_starts_from_where_the_body_is() -> None:
    """A turn asked for mid-turn starts from the body's yaw at that moment."""
    move = BreathingMove(
        interpolation_start_pose=create_head_pose(0, 0, 0, 0, 0, 0, degrees=True),
        interpolation_start_antennas=(-0.1745, 0.1745),
    )
    move.turn_body(0.6, 2.0, 0.0)
    move.turn_body(-0.2, 2.0, 1.0)
    assert move.evaluate(1.0)[2] == pytest.approx(0.3)
    assert move.evaluate(3.0)[2] == pytest.approx(-0.2)


def _robot(body_yaw: float = 0.0) -> MagicMock:
    robot = MagicMock()
    robot.get_current_joint_positions.return_value = ([body_yaw] + [0.0] * 6, [-0.1745, 0.1745])
    robot.get_current_head_pose.return_value = create_head_pose(0, 0, 0, 0, 0, body_yaw, degrees=False)
    return robot


def test_breathing_starts_from_the_robots_present_body_yaw() -> None:
    """Idle breathing reads the body yaw from joint 0 when it begins."""
    manager = MovementManager(_robot(0.5))
    t = manager._now() + manager.idle_inactivity_delay + 1.0
    manager._update_primary_motion(t)
    (move,) = manager.move_queue
    assert isinstance(move, BreathingMove) and move.start_body_yaw == pytest.approx(0.5)


def test_an_idle_turn_turns_the_breathing_body() -> None:
    """turn_idle_body applies to the current breathing move at once."""
    manager = MovementManager(_robot())
    t = manager._now() + manager.idle_inactivity_delay + 1.0
    manager._update_primary_motion(t)
    manager._manage_move_queue(t)
    assert isinstance(manager.state.current_move, BreathingMove)
    manager._handle_command("turn_idle_body", (0.6, 2.0), t + 1.0)
    assert manager.state.current_move.evaluate(3.0)[2] == pytest.approx(0.6)


def test_a_turn_before_breathing_starts_waits_for_it() -> None:
    """A turn asked for before breathing begins starts with the next breathing."""
    manager = MovementManager(_robot())
    t0 = manager._now()
    manager._handle_command("turn_idle_body", (0.6, 2.0), t0)
    assert manager._pending_turn == (0.6, 2.0)
    t = t0 + manager.idle_inactivity_delay + 1.0
    manager._update_primary_motion(t)
    manager._manage_move_queue(t)
    move = manager.state.current_move
    assert isinstance(move, BreathingMove) and manager._pending_turn is None
    assert move.evaluate(2.0)[2] == pytest.approx(0.6)


def test_a_hold_keeps_the_body_yaw_unless_given_one() -> None:
    """A hold without a body yaw keeps the last commanded one."""
    manager = MovementManager(_robot())
    manager._last_commanded_pose = (np.eye(4), (0.0, 0.0), 0.4)
    t = manager._now()
    manager._handle_command("hold_pose", (np.eye(4), (0.2, -0.2), 1.0), t)
    assert manager.move_queue[-1].target_body_yaw == pytest.approx(0.4)
    manager._handle_command("hold_pose", (np.eye(4), (0.2, -0.2), 1.0, 0.1), t)
    assert manager.move_queue[-1].target_body_yaw == pytest.approx(0.1)


def test_a_move_without_a_body_yaw_keeps_the_last_one() -> None:
    """A move that returns no body yaw leaves the body where it is."""

    class _NoYaw:
        duration = 10.0

        def evaluate(self, t: float):
            return (np.eye(4), np.array([0.0, 0.0]), None)

    manager = MovementManager(_robot())
    manager.state.last_primary_pose = (np.eye(4), (0.0, 0.0), 0.4)
    t = manager._now()
    manager.state.current_move = _NoYaw()
    manager.state.move_start_time = t
    assert manager._get_primary_pose(t)[2] == pytest.approx(0.4)


def test_start_commands_the_robots_present_pose_not_neutral() -> None:
    """The first command is the robot's present pose.

    The startup snap: the loop used to command neutral, body yaw 0 and
    antennas (0, 0), for the 0.3 s before breathing began.
    """
    robot = _robot(0.5)
    manager = MovementManager(robot)
    manager.start()
    try:
        assert _wait_for(lambda: robot.set_target.called)
        first = robot.set_target.call_args_list[0].kwargs
        assert first["body_yaw"] == pytest.approx(0.5)
        assert first["antennas"] == pytest.approx((-0.1745, 0.1745))
    finally:
        manager.stop(reset_to_neutral=False)


# --- the companion's wake from the fold ---------------------------------------

# The supervisor's folded pose (reachy-companion body.py, Pose.FOLDED).
_FOLD_HEAD = create_head_pose(x=-0.021, y=0, z=-0.044, roll=0, pitch=0.426, yaw=0, degrees=False, mm=False)
_FOLD_ANTENNAS = (-3.05, 3.05)


def test_the_ease_out_of_the_fold_is_slow_and_ends_inside_the_settle() -> None:
    """The ease out of the fold takes its time from the distance.

    The owner, 2026-10-04: woken from the fold he "POPPED UP like a
    spring-loaded snake-in-a-can". A fixed 1.0 s ease moved the antennas
    about 2.9 rad. The ease is capped below the supervisor's 3 s
    press-settle window.
    """
    move = BreathingMove(interpolation_start_pose=_FOLD_HEAD, interpolation_start_antennas=_FOLD_ANTENNAS)
    assert 2.0 <= move.interpolation_duration <= 2.5


def test_a_short_ease_keeps_the_old_one_second() -> None:
    """From near neutral (after a dance, a hold) the ease is still about 1 s."""
    move = BreathingMove(
        interpolation_start_pose=create_head_pose(0, 0, 0, 0, 0, 0, degrees=True),
        interpolation_start_antennas=(-0.3, 0.3),
    )
    assert move.interpolation_duration == pytest.approx(1.0)


def test_the_ease_starts_and_ends_at_rest() -> None:
    """Min-jerk, not a straight line: no jump in speed when it begins or ends."""
    move = BreathingMove(interpolation_start_pose=_FOLD_HEAD, interpolation_start_antennas=_FOLD_ANTENNAS)
    d = move.interpolation_duration
    step = d / 100
    start = move.evaluate(0.0)[1]
    early = move.evaluate(step)[1]
    # A straight line would have covered 1% of the way; min-jerk covers ~0.001%.
    assert abs(early[1] - start[1]) < 0.001 * abs(start[1] - 0.1745)
    late = move.evaluate(d - step)[1]
    end = move.evaluate(d)[1]
    assert abs(end[1] - late[1]) < 0.001
    np.testing.assert_allclose(move.evaluate(d)[1], move.evaluate(d + 1e-9)[1], atol=1e-6)


def test_idle_breathing_out_of_the_fold_takes_its_time() -> None:
    """The manager no longer forces 1.0 s on the breathing it starts."""
    robot = MagicMock()
    robot.get_current_joint_positions.return_value = ([0.0] * 7, list(_FOLD_ANTENNAS))
    robot.get_current_head_pose.return_value = _FOLD_HEAD
    manager = MovementManager(robot)
    t = manager._now() + manager.idle_inactivity_delay + 1.0
    manager._update_primary_motion(t)
    (move,) = manager.move_queue
    assert move.interpolation_duration > 2.0


# --- the companion's still start (R-36) ---------------------------------------


def test_a_still_start_holds_the_robots_present_pose_before_anything_moves() -> None:
    """A still start holds the robot where it is.

    Started by the supervisor while folded, the app must not lift the robot:
    breathing waits for a pose command.
    """
    manager = MovementManager(_robot(0.4))
    manager._seed_from_robot()
    manager._queue_hold_still()
    name, (head, antennas, duration, body_yaw, _) = manager._command_queue.get_nowait()
    assert name == "hold_pose"
    np.testing.assert_allclose(head, create_head_pose(0, 0, 0, 0, 0, 0.4, degrees=False))
    assert antennas == (-0.1745, 0.1745) and body_yaw == pytest.approx(0.4)
    t = manager._now()
    manager._handle_command(name, (head, antennas, duration, body_yaw), t)
    manager._update_primary_motion(t + 5.0)  # well past the 0.3 s breathing delay
    assert manager.is_holding()
    assert not any(isinstance(m, BreathingMove) for m in manager.move_queue)


# --- the companion: a queued move preempts the supervisor's hold (R-39) -----------


def _held_manager() -> tuple[MovementManager, float]:
    manager = MovementManager(_robot())
    manager._seed_from_robot()
    t = manager._now()
    attentive = create_head_pose(0, 0, 0, 0, -6, 0, degrees=True)
    manager._handle_command("hold_pose", (attentive, (-0.4, 0.4), 0.8, 0.2), t)
    manager._update_primary_motion(t)
    assert isinstance(manager.state.current_move, HoldPoseMove)
    return manager, t


def test_a_queued_move_runs_while_a_pose_is_held_and_the_hold_comes_back() -> None:
    """2026-10-06 07:10: move_head right returned 'looking right' three times and
    nothing moved, because the ENGAGED hold never ends and the queue waits."""
    manager, t = _held_manager()
    look = GotoQueueMove(target_head_pose=create_head_pose(0, 0, 0, 0, 0, -30, degrees=True), duration=1.0)
    manager._handle_command("queue_move", look, t + 0.1)
    manager._update_primary_motion(t + 0.2)
    assert manager.state.current_move is look
    assert manager.is_holding()  # the supervisor's hold is set aside, not dropped

    manager._update_primary_motion(t + 1.3)  # the look has ended
    back = manager.state.current_move
    assert isinstance(back, HoldPoseMove)
    np.testing.assert_allclose(back.target_antennas, (-0.4, 0.4))
    assert back.target_body_yaw == pytest.approx(0.2)


def test_a_new_hold_or_a_release_replaces_the_one_set_aside() -> None:
    manager, t = _held_manager()
    look = GotoQueueMove(target_head_pose=create_head_pose(0, 0, 0, 0, 0, -30, degrees=True), duration=1.0)
    manager._handle_command("queue_move", look, t + 0.1)
    manager._update_primary_motion(t + 0.2)
    manager._handle_command("release_hold", None, t + 0.3)
    manager._update_primary_motion(t + 1.3)
    assert not isinstance(manager.state.current_move, HoldPoseMove)
    assert not manager.is_holding()


# --- the review of 2026-10-06: a recorded move keeps the body's facing --------------


from reachy_mini.motion.move import Move  # noqa: E402


class _FrontFacingMove(Move):  # type: ignore[misc]
    """A recorded move as the library holds one: about a body facing front."""

    relative_to_body = True

    @property
    def duration(self) -> float:
        return 1.0

    def evaluate(self, t: float):
        return create_head_pose(0, 0, 0, 0, 10, 0, degrees=True), np.array([0.3, -0.3]), 0.0


def test_a_recorded_move_turns_with_the_body_it_starts_on() -> None:
    """Facing a person at +0.7 rad, an emotion or a cue must not swing the body to
    the front and back (it did, at every wake word)."""
    manager = MovementManager(_robot(0.7))
    manager._seed_from_robot()
    t = manager._now()
    attentive = create_head_pose(0, 0, 0, 0, -6, 0, degrees=True)
    manager._handle_command("hold_pose", (attentive, (-0.4, 0.4), 0.8, 0.7), t)
    manager._update_primary_motion(t)
    manager._update_primary_motion(t + 1.0)  # the hold has arrived
    manager._handle_command("queue_move", _FrontFacingMove(), t + 1.1)
    manager._update_primary_motion(t + 1.2)

    head, _antennas, body_yaw = manager._get_primary_pose(t + 1.3)
    assert body_yaw == pytest.approx(0.7)
    yaw = float(np.arctan2(head[1, 0], head[0, 0]))
    assert yaw == pytest.approx(0.7, abs=1e-6)  # the head turns with the body



# --- the companion's micro-moves as one queued move (2026-10-10) ------------------------


def _pose(pitch: float = 0.0) -> np.ndarray:
    from reachy_mini.utils import create_head_pose

    return create_head_pose(0, 0, 0, 0, pitch, 0, degrees=False)


def test_a_pose_sequence_eases_to_each_frame_and_holds_it() -> None:
    """Ease into each frame and hold it, as one move.

    One message for a whole micro-move, played on the app's own loop: fewer requests
    than one hold per frame (the owner, 2026-10-10).
    """
    move = PoseSequenceMove(
        frames=[
            (_pose(0.03), (0.0, 0.2), 0.0, 0.8, 0.3),  # dip, eased in over 0.8 s, held 0.3 s
            (_pose(0.0), (0.0, 0.0), 0.0, 1.0, 0.0),  # back, over 1 s
        ],
        start=(_pose(0.0), (0.0, 0.0), 0.0),
    )
    assert move.duration == pytest.approx(2.1)
    head, antennas, _ = move.evaluate(0.4)  # half way in
    assert antennas[1] == pytest.approx(0.1)
    head, antennas, _ = move.evaluate(1.0)  # holding the dip
    np.testing.assert_allclose(head, _pose(0.03), atol=1e-9)
    assert antennas[1] == pytest.approx(0.2)
    head, antennas, _ = move.evaluate(2.1)  # the end: the last frame exactly
    np.testing.assert_allclose(head, _pose(0.0), atol=1e-9)
    assert antennas[1] == pytest.approx(0.0)


def test_a_sequence_sets_the_hold_aside_and_the_hold_comes_back() -> None:
    """Set the hold aside for the sequence, then hold it again."""
    robot = MagicMock()
    manager = MovementManager(robot)
    manager.hold_pose(_pose(0.0), (0.0, 0.0), 0.1)
    manager._poll_signals(0.0)
    manager._update_primary_motion(0.0)
    assert manager.is_holding()

    manager.play_sequence([(_pose(0.03), (0.0, 0.2), 0.0, 0.2, 0.0), (_pose(0.0), (0.0, 0.0), 0.0, 0.2, 0.0)])
    manager._poll_signals(0.5)
    manager._update_primary_motion(0.5)
    assert isinstance(manager.state.current_move, PoseSequenceMove)
    manager._update_primary_motion(2.0)  # past its 0.4 s
    manager._update_primary_motion(2.01)
    assert manager.is_holding()  # the still pose held again


def test_a_sequence_frame_without_a_body_yaw_keeps_the_starting_yaw() -> None:
    """Keep the starting body yaw for a frame that names none."""
    robot = MagicMock()
    manager = MovementManager(robot)
    manager._last_commanded_pose = (_pose(0.0), (0.0, 0.0), 0.4)
    manager.play_sequence([(_pose(0.03), (0.0, 0.0), None, 0.2, 0.0)])
    manager._poll_signals(0.0)
    manager._update_primary_motion(0.0)
    _, _, yaw = manager.state.current_move.evaluate(0.2)
    assert yaw == pytest.approx(0.4)


def test_a_listening_change_inside_the_debounce_is_deferred_not_dropped() -> None:
    """The companion, 2026-10-19: speech_started then speech_stopped within 0.15 s dropped
    the stop; listening stayed on with no session, and breathing never resumed."""
    manager = MovementManager(MagicMock())
    now = manager._now()
    manager._last_listening_toggle_time = now - 1.0
    manager._handle_command("set_listening", True, now)
    assert manager._is_listening is True
    manager._handle_command("set_listening", False, now)  # inside the debounce
    assert manager._is_listening is True and manager._pending_listening is False
    manager._last_listening_toggle_time = manager._now() - manager._listening_debounce_s
    manager._poll_signals(manager._now())
    assert manager._is_listening is False and manager._pending_listening is None


def test_a_later_change_replaces_a_deferred_one() -> None:
    manager = MovementManager(MagicMock())
    now = manager._now()
    manager._last_listening_toggle_time = now  # every change below is inside the debounce
    manager._handle_command("set_listening", True, now)
    manager._handle_command("set_listening", False, now)
    assert manager._pending_listening is None and manager._is_listening is False  # cancelled
    manager._last_listening_toggle_time = manager._now() - manager._listening_debounce_s
    manager._poll_signals(manager._now())
    assert manager._is_listening is False  # the last word wins: no freeze left behind


def test_breathing_resumes_once_a_deferred_stop_applies() -> None:
    manager = MovementManager(MagicMock())
    manager.current_robot.get_current_joint_positions.return_value = ([0.0] * 7, (0.0, 0.0))
    manager.current_robot.get_current_head_pose.return_value = create_head_pose(
        0, 0, 0, 0, 0, 0, degrees=True
    )
    now = manager._now()
    manager._last_listening_toggle_time = now - 1.0
    manager._handle_command("set_listening", True, now)
    manager._handle_command("set_listening", False, now)
    manager.state.last_activity_time = now - 10.0
    manager._manage_breathing(now)
    assert manager._breathing_active is False  # still listening: no breathing
    manager._last_listening_toggle_time = manager._now() - manager._listening_debounce_s
    later = manager._now()
    manager._poll_signals(later)
    manager.state.last_activity_time = later - 10.0
    manager._manage_breathing(later)
    assert manager._breathing_active is True


@pytest.mark.parametrize("sequence", [(False, True, False), (True, False, True)])
def test_the_last_listening_request_wins_through_the_public_api(sequence) -> None:
    """The review: start applied, a stop deferred, then a start again was dropped by the
    shortcut (it matched the applied state), and the stale deferred stop applied later."""
    manager = MovementManager(MagicMock())
    first, *rest = sequence
    manager._last_listening_toggle_time = manager._now() - 1.0
    manager.set_listening(first)
    manager._poll_signals(manager._now())
    manager._publish_shared_state()
    for value in rest:  # both inside the debounce
        manager.set_listening(value)
        manager._poll_signals(manager._now())
        manager._publish_shared_state()
    manager._last_listening_toggle_time = manager._now() - manager._listening_debounce_s
    manager._poll_signals(manager._now())
    assert manager._is_listening is sequence[-1] and manager._pending_listening is None


def _breather() -> BreathingMove:
    return BreathingMove(
        interpolation_start_pose=create_head_pose(0, 0, 0, 0, 0, 0, degrees=True),
        interpolation_start_antennas=(0.0, 0.0),
        interpolation_duration=1.0,
    )


def _z_and_pitch(move: BreathingMove, t: float) -> tuple[float, float]:
    head, _, _ = move.evaluate(t)
    return float(head[2, 3]), float(-math.asin(head[2, 0]))  # z, pitch (positive downward)


def test_breathing_defaults_reproduce_the_unscaled_motion() -> None:
    """Rate 1, depth 1, pitch 0 give exactly sin-of-time breathing, sampled at any times."""
    move = _breather()
    assert (move.rate_scale, move.depth_scale, move.pitch_offset) == (1.0, 1.0, 0.0)
    for t in (1.0, 3.7, 12.5, 12.6, 40.0, 91.3):
        head, antennas, _ = move.evaluate(t)
        bt = t - 1.0
        assert head[2, 3] == pytest.approx(0.003 * math.sin(2 * math.pi * 0.1 * bt), abs=1e-9)
        sway = move.antenna_sway_amplitude * math.sin(2 * math.pi * move.antenna_frequency * bt)
        np.testing.assert_allclose(antennas, [sway, -sway], atol=1e-9)
        assert _z_and_pitch(_breather(), t)[1] == pytest.approx(0.0, abs=1e-12)


def test_breathing_depth_and_rate_scale_the_motion() -> None:
    """Depth 1.3 scales the z swing; rate 1.3 speeds the sine up by the same factor."""
    deep = _breather()
    deep.depth_scale = 1.3
    z, _ = _z_and_pitch(deep, 1.0 + 2.5)  # the peak at the default rate: sin(pi/2)
    assert z == pytest.approx(0.003 * 1.3, rel=1e-6)

    fast = _breather()
    fast.rate_scale = 1.3
    for step in range(1, 101):  # 2.0 s in 0.02 s steps, as the motor loop does
        z, _ = _z_and_pitch(fast, 1.0 + step * 0.02)
    assert z == pytest.approx(0.003 * math.sin(2 * math.pi * 0.1 * 1.3 * 2.0), abs=1e-5)


def _trace(move: BreathingMove, t0: float, t1: float, dt: float = 0.02) -> list[float]:
    out = []
    t = t0
    while t <= t1 + 1e-9:
        out.append(_z_and_pitch(move, t)[0])
        t += dt
    return out


def test_breathing_phase_is_continuous_when_the_rate_changes_mid_cycle() -> None:
    """A rate change moves no sample further than the default motion's own largest step."""
    default = _trace(_breather(), 1.0, 61.0)
    default_max = max(abs(b - a) for a, b in zip(default, default[1:]))

    for new_rate, allowed in ((0.7, default_max), (1.3, default_max * 1.3)):
        move = _breather()
        first = _trace(move, 1.0, 30.3)
        move.rate_scale = new_rate
        second = _trace(move, 30.32, 61.0)
        series = first + second
        worst = max(abs(b - a) for a, b in zip(series, series[1:]))
        assert worst <= allowed * 1.01, (new_rate, worst, allowed)


def test_breathing_pitch_offset_eases_in_over_about_two_seconds() -> None:
    """The resting pitch moves toward the offset smoothly: not at once, nearly there in 2 s."""
    pitches = []
    fresh = _breather()
    fresh.evaluate(0.5)  # under way; the mood then asks for a new resting pitch
    fresh.pitch_offset = 0.04
    t = 1.0
    while t <= 8.0:
        pitches.append(_z_and_pitch(fresh, t)[1])
        t += 0.02
    assert pitches[0] < 0.004  # not a jump
    assert max(abs(b - a) for a, b in zip(pitches, pitches[1:])) < 0.002
    assert 0.8 * 0.04 < pitches[int(2.0 / 0.02)] < 0.99 * 0.04
    assert pitches[-1] == pytest.approx(0.04, abs=1e-3)


def test_manager_hands_the_breathing_feel_to_the_current_and_to_a_new_breathing_move() -> None:
    """set_breathing reaches a current BreathingMove and survives into the next one."""
    manager = MovementManager(MagicMock())
    manager.set_breathing(0.8, 1.2, -0.03)
    manager._poll_signals(manager._now())  # no breathing current: stored for the next
    assert manager.breathing_feel == (0.8, 1.2, -0.03)

    current = _breather()
    manager.state.current_move = current
    manager.state.move_start_time = manager._now()
    manager.set_breathing(1.1, 0.9, 0.02)
    manager._poll_signals(manager._now())
    assert (current.rate_scale, current.depth_scale, current.pitch_offset) == (1.1, 0.9, 0.02)


def _idle_manager_breathing(manager: MovementManager) -> BreathingMove:
    """Idle the manager past its inactivity delay and return the BreathingMove it starts."""
    manager.current_robot.get_current_joint_positions.return_value = ([0.0] * 7, (0.0, 0.0))
    manager.current_robot.get_current_head_pose.return_value = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
    now = manager._now()
    manager.state.last_activity_time = now - 100.0
    manager._manage_breathing(now)
    manager._update_primary_motion(now)
    manager._update_primary_motion(now)
    move = manager.state.current_move
    assert isinstance(move, BreathingMove)
    return move


def test_a_breathing_move_the_manager_starts_takes_the_stored_feel() -> None:
    manager = MovementManager(MagicMock())
    manager.set_breathing(0.8, 1.2, -0.03)
    manager._poll_signals(manager._now())
    move = _idle_manager_breathing(manager)
    assert (move.rate_scale, move.depth_scale, move.pitch_offset) == (0.8, 1.2, -0.03)


def test_set_breathing_ignores_a_non_finite_value() -> None:
    manager = MovementManager(MagicMock())
    manager.set_breathing(1.1, 0.9, 0.02)
    manager._poll_signals(manager._now())
    for bad in ((float("nan"), 1.0, 0.0), (1.0, float("inf"), 0.0), (1.0, 1.0, float("nan"))):
        manager.set_breathing(*bad)
        manager._poll_signals(manager._now())
    assert manager.breathing_feel == (1.1, 0.9, 0.02)


def test_breathing_depth_scales_the_antenna_sway() -> None:
    move = _breather()
    move.depth_scale = 1.3
    _, antennas, _ = move.evaluate(1.0 + 1.0)  # a quarter cycle of the 0.25 Hz sway: the peak
    assert antennas[0] == pytest.approx(move.antenna_sway_amplitude * 1.3, rel=1e-6)


def test_breathing_antennas_are_continuous_when_the_rate_changes_mid_cycle() -> None:
    def antenna_series(move: BreathingMove, t0: float, t1: float) -> list[float]:
        out, t = [], t0
        while t <= t1 + 1e-9:
            out.append(float(move.evaluate(t)[1][0]))
            t += 0.02
        return out

    base = antenna_series(_breather(), 1.0, 61.0)
    base_max = max(abs(b - a) for a, b in zip(base, base[1:]))
    move = _breather()
    first = antenna_series(move, 1.0, 30.3)
    move.rate_scale = 0.7
    series = first + antenna_series(move, 30.32, 61.0)
    assert max(abs(b - a) for a, b in zip(series, series[1:])) <= base_max * 1.01


def test_breathing_restarts_without_a_nod_when_the_resting_pitch_is_nonzero() -> None:
    """The head lowered at the offset stays there when breathing restarts: pitch never dips."""
    move = BreathingMove(
        interpolation_start_pose=create_head_pose(0, 0, 0, 0, 0.04, 0, degrees=False),
        interpolation_start_antennas=(0.0, 0.0),
        interpolation_duration=1.0,
    )
    move.pitch_offset = 0.04
    pitches = []
    t = 0.0
    while t <= 8.0:
        pitches.append(_z_and_pitch(move, t)[1])
        t += 0.02
    assert all(b >= a - 1e-9 for a, b in zip(pitches, pitches[1:]))
    assert min(pitches) == pytest.approx(0.04, abs=1e-6)


def test_breathing_pitch_ease_starts_from_rest() -> None:
    move = _breather()
    move.evaluate(0.5)
    move.pitch_offset = 0.05
    pitches = [_z_and_pitch(move, 1.0 + i * 0.02)[1] for i in range(4)]
    first_step = pitches[1] - pitches[0]
    assert first_step < 0.05 / 0.7 * 0.02 * 0.2  # well under the full-speed first step


def test_a_depth_change_near_a_peak_moves_no_further_than_the_default_motion_per_tick() -> None:
    """Depth eases in: z and the antennas step no more than the unscaled motion's own largest step."""

    def series(move: BreathingMove, start: float, end: float, switch_at: float | None, to: float) -> tuple[list, list]:
        zs, ants, t = [], [], start
        while t <= end + 1e-9:
            if switch_at is not None and t >= switch_at:
                move.depth_scale = to
            head, antennas, _ = move.evaluate(t)
            zs.append(float(head[2, 3]))
            ants.append(float(antennas[0]))
            t += 0.02
        return zs, ants

    def worst(xs: list) -> float:
        return max(abs(b - a) for a, b in zip(xs, xs[1:]))

    base_z, base_a = series(_breather(), 1.0, 31.0, None, 1.0)
    for peak_bt in (2.5, 1.0):  # a peak of the z breath, a peak of the antenna sway
        for to in (1.3, 0.7):
            move = _breather()
            move.depth_scale = 1.3 if to == 0.7 else 0.7
            z, a = series(move, 1.0, 31.0, 1.0 + 20.0 + peak_bt, to)
            assert worst(z) <= worst(base_z) * 1.3 * 1.01
            assert worst(a) <= worst(base_a) * 1.3 * 1.01
            # the jump itself: the one-step version moves z ~1 mm; the eased one stays far under it
            assert worst(z) < 0.0003 and worst(a) < 0.01


def test_a_set_that_lands_after_a_breathing_move_is_queued_still_reaches_it() -> None:
    manager = MovementManager(MagicMock())
    manager.current_robot.get_current_joint_positions.return_value = ([0.0] * 7, (0.0, 0.0))
    manager.current_robot.get_current_head_pose.return_value = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
    now = manager._now()
    manager.state.last_activity_time = now - 100.0
    manager._manage_breathing(now)  # queues the move
    assert any(isinstance(m, BreathingMove) for m in manager.move_queue)
    manager.set_breathing(0.8, 1.2, 0.04)
    manager._poll_signals(now)  # the next tick: the set lands before the pop
    manager._update_primary_motion(now)
    move = manager.state.current_move
    assert isinstance(move, BreathingMove)
    assert (move.rate_scale, move.depth_scale, move.pitch_offset) == (0.8, 1.2, 0.04)


def test_a_body_yaw_past_the_limits_is_held_there_and_the_head_turns_back_with_it() -> None:
    """11-06, the owner: the pose system operates the body safely and consumers obey its limits.
    An emotion's +62 on a body at +105 stops at the commanded +106 (-115 on the right), head and
    body together, so the recorded head-to-body shape stays."""
    import math

    from reachy_mini.utils import create_head_pose
    from reachy_mini_conversation_app.moves import _within_body_range

    head = create_head_pose(0, 0, 0, 0, 0, math.radians(167), degrees=False)
    out, body = _within_body_range(head, math.radians(167))
    assert math.degrees(body) == pytest.approx(106.0)
    assert math.degrees(math.atan2(out[1, 0], out[0, 0])) == pytest.approx(106.0)

    head = create_head_pose(0, 0, 0, 0, 0, math.radians(-158), degrees=False)
    out, body = _within_body_range(head, math.radians(-160))
    assert math.degrees(body) == pytest.approx(-115.0)
    assert math.degrees(math.atan2(out[1, 0], out[0, 0])) == pytest.approx(-113.0)  # 2 off the body

    same, inside = _within_body_range(head, 1.0)
    assert inside == 1.0 and same is head


def test_the_body_limits_follow_the_companions_facing_settings(tmp_path: Path) -> None:
    """One number on the robot: BODY_YAW_LOW and BODY_YAW_HIGH are the companion's facing.TURN_RIGHT_DEG
    and TURN_LEFT_DEG (ticket 217), read once at import. A fresh interpreter sees each case: a companion
    with other limits, one with a limit outside the range, and none to import (the app's defaults)."""
    import sys
    import subprocess

    (tmp_path / "app_tools").mkdir()
    package = tmp_path / "src" / "reachy_companion"
    (package / "perception").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "perception" / "__init__.py").write_text("")

    def limits(left: float | None, right: float | None) -> tuple[float, float]:
        env = {k: v for k, v in os.environ.items() if k != companion.TOOLS_ENV} | {"PYTHONDONTWRITEBYTECODE": "1"}
        # The child imports the same moves.py as this process, not the one a venv's editable path names.
        src = str(Path(companion.__file__).resolve().parents[1])
        env["PYTHONPATH"] = os.pathsep.join([src, *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])])
        facing = package / "perception" / "facing.py"
        facing.unlink(missing_ok=True)
        if left is not None:
            facing.write_text(f"TURN_LEFT_DEG = {left!r}\nTURN_RIGHT_DEG = {right!r}\n")
        env[companion.TOOLS_ENV] = str(tmp_path / "app_tools")
        code = "from reachy_mini_conversation_app import moves; print(moves.BODY_YAW_LOW, moves.BODY_YAW_HIGH)"
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        low, high = out.stdout.split()
        return float(low), float(high)

    defaults = (math.radians(-115), math.radians(106))
    assert limits(90.0, 80.0) == pytest.approx((math.radians(-80), math.radians(90)))
    assert limits(170.0, 5.0) == pytest.approx(defaults)
    assert limits(None, None) == pytest.approx(defaults)


@pytest.mark.parametrize("start, limit", [(140.0, 106.0), (-150.0, -115.0)])
def test_a_body_already_past_the_limit_steps_inward_without_a_jump(start: float, limit: float) -> None:
    """A body read past the limit at start (or left there): each send moves it at most the turn
    speed, head and body together, and it stays at the limit once there."""
    import math

    from reachy_mini.utils import create_head_pose
    from reachy_mini_conversation_app.moves import BODY_INWARD_STEP

    robot = MagicMock()
    head = create_head_pose(0, 0, 0, 0, 0, math.radians(start), degrees=False)
    robot.get_current_head_pose.return_value = head
    robot.get_current_joint_positions.return_value = ([math.radians(start)] + [0.0] * 6, (0.0, 0.0))
    manager = MovementManager(robot)
    manager._seed_from_robot()

    def world_yaw(pose: np.ndarray) -> float:
        return math.atan2(pose[1, 0], pose[0, 0])

    sent_body, sent_head = [math.radians(start)], [math.radians(start)]
    for _ in range(int(abs(start - limit) / math.degrees(BODY_INWARD_STEP)) + 5):
        manager._issue_control_command(head, (0.0, 0.0), math.radians(start))  # the pose it holds
        kwargs = robot.set_target.call_args.kwargs
        sent_body.append(kwargs["body_yaw"])
        sent_head.append(world_yaw(kwargs["head"]))

    steps = np.abs(np.diff(sent_body))
    assert steps.max() <= BODY_INWARD_STEP + 1e-9
    assert np.abs(np.diff(sent_head)).max() <= BODY_INWARD_STEP + 1e-9
    assert steps[0] == pytest.approx(BODY_INWARD_STEP)  # it does move at once
    assert math.degrees(sent_body[-1]) == pytest.approx(limit)
    assert math.degrees(sent_head[-1]) == pytest.approx(limit)


def test_a_body_inside_the_limits_follows_its_command_at_once() -> None:
    """Only a body past the limit is rate limited: a move inside the range plays as recorded."""
    import math

    robot = MagicMock()
    manager = MovementManager(robot)
    manager._last_commanded_pose = (np.eye(4), (0.0, 0.0), math.radians(50))
    manager._issue_control_command(np.eye(4), (0.0, 0.0), math.radians(90))
    assert robot.set_target.call_args.kwargs["body_yaw"] == pytest.approx(math.radians(90))


def test_a_gaze_hold_never_cuts_a_playing_move() -> None:
    """The companion's gaze in conversation (11-02): over a hold it replaces the hold; over
    anything else playing (an emotion, a cue) it is skipped."""
    robot = MagicMock()
    robot.get_current_joint_positions.return_value = ([0.0] * 6, [0.0, 0.0])
    robot.get_current_head_pose.return_value = np.eye(4)
    manager = MovementManager(robot)
    pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
    gazed = create_head_pose(0, 0, 0, 0, 0, 12, degrees=True)
    t0 = manager._now()
    manager._handle_command("hold_pose", (pose, (0.2, -0.2), 1.0, None), t0)
    manager._manage_move_queue(t0)
    manager._handle_command("hold_pose", (gazed, (0.2, -0.2), 0.3, None, True), t0)
    assert len(manager.move_queue) == 1  # over a hold: the gaze replaces it

    manager._manage_move_queue(t0)
    emotion = MagicMock(duration=2.0)
    manager.state.current_move = emotion  # an emotion is playing
    manager._handle_command("hold_pose", (gazed, (0.2, -0.2), 0.3, None, True), t0)
    assert manager.state.current_move is emotion and not manager.move_queue


def _watching_manager() -> MovementManager:
    robot = MagicMock()
    robot.get_current_joint_positions.return_value = ([0.0] * 6, [0.0, 0.0])
    robot.get_current_head_pose.return_value = np.eye(4)
    return MovementManager(robot)


def test_a_watched_move_is_released_once_it_has_played() -> None:
    """The event is set when the move ends, not when it is queued.

    Look closer: the companion's LookAfterMove.tla `Play`, `Settle`.
    """
    import threading

    manager = _watching_manager()
    look = GotoQueueMove(target_head_pose=create_head_pose(0, 0, 0, 0, -30, 0, degrees=True), duration=1.0)
    done = threading.Event()
    t0 = manager._now()
    manager._handle_command("queue_watched", (look, done), t0)
    manager._update_primary_motion(t0)
    assert manager.state.current_move is look and not done.is_set()
    manager._update_primary_motion(t0 + 0.5)
    assert not done.is_set()
    manager._update_primary_motion(t0 + 1.1)
    assert done.is_set()


def test_a_watched_move_a_hold_drops_is_released() -> None:
    """A turn's hold clears the queue (LookAfterMove `Send`): the waiting tool is let go."""
    import threading

    manager = _watching_manager()
    look = GotoQueueMove(target_head_pose=create_head_pose(0, 0, 0, 0, -30, 0, degrees=True), duration=1.0)
    done = threading.Event()
    t0 = manager._now()
    manager._handle_command("queue_watched", (look, done), t0)
    manager._handle_command("hold_pose", (create_head_pose(0, 0, 0, 0, 0, 0, degrees=True), (0.0, 0.0), 1.0), t0)
    manager._update_primary_motion(t0)
    assert done.is_set()


def _adopted(manager: MovementManager, at_yaw: float, clock: list[float]) -> MagicMock:
    """Hand the manager a new link on a robot found at `at_yaw`, with its clock held at clock[0]."""
    robot = manager.current_robot
    robot.get_current_joint_positions.return_value = ([at_yaw] + [0.0] * 6, [0.3, -0.3])
    robot.get_current_head_pose.return_value = create_head_pose(0, 0, 0, 0, 0, at_yaw, degrees=False)
    manager._now = lambda: clock[0]  # type: ignore[method-assign]
    client = MagicMock()
    adopted = manager.adopt_client(client)
    assert robot.client is not client and not adopted.is_set()  # the control loop alone puts it in place
    manager._poll_signals(clock[0])
    assert robot.client is client and adopted.is_set()
    return robot


def _largest_steps(poses: list[tuple]) -> tuple[float, float, float]:
    """Return the largest turn of the head, of an antenna and of the body between two poses in a row."""
    pairs = list(zip(poses, poses[1:]))
    return (
        max(moves.distance_between_poses(a[0], b[0])[1] for a, b in pairs),
        max(abs(x - y) for a, b in pairs for x, y in zip(a[1], b[1])),
        max(abs(a[2] - b[2]) for a, b in pairs),
    )


def _assert_no_jump(poses: list[tuple]) -> None:
    head, antenna, body = _largest_steps(poses)
    tick = 1.0 / moves.CONTROL_LOOP_FREQUENCY_HZ
    assert head <= moves.EASE_HEAD_TURN_SPEED * tick * 1.01
    assert antenna <= moves.EASE_ANTENNA_SPEED * tick * 1.01
    assert body <= moves.TURN_SPEED * tick * 1.01


class _LinkedRobot:
    """A robot that goes where it is told, and takes nothing while its link is down."""

    def __init__(self) -> None:
        self.client: object = None
        self.is_up = True
        self.pose = (create_head_pose(0, 0, 0, 0, 0, 0), (0.0, 0.0), 0.0)
        self.poses = [self.pose]

    def set_target(self, head: np.ndarray, antennas: tuple, body_yaw: float) -> None:
        if not self.is_up:
            raise ConnectionError("Lost connection with the server.")
        self.pose = (np.asarray(head), (float(antennas[0]), float(antennas[1])), float(body_yaw))
        self.poses.append(self.pose)

    def get_current_head_pose(self) -> np.ndarray:
        return self.pose[0]

    def get_current_joint_positions(self) -> tuple[list[float], list[float]]:
        return [self.pose[2]] + [0.0] * 6, list(self.pose[1])


def _turned_pose(yaw_degrees: float, antenna: float = 0.0) -> tuple:
    return create_head_pose(0, 0, 0, 0, 0, yaw_degrees), (antenna, -antenna), math.radians(yaw_degrees)


def test_the_first_pose_on_a_new_link_is_beside_the_robots_own() -> None:
    clock = [100.0]
    manager = MovementManager(_robot())
    robot = _adopted(manager, at_yaw=0.1, clock=clock)
    manager._issue_control_command(*_turned_pose(60))
    sent = robot.set_target.call_args.kwargs
    present = (create_head_pose(0, 0, 0, 0, 0, 0.1, degrees=False), (0.3, -0.3), 0.1)
    _assert_no_jump([present, (sent["head"], sent["antennas"], sent["body_yaw"])])


def test_a_link_that_recovers_by_itself_brings_no_jump() -> None:
    robot = _LinkedRobot()
    manager = MovementManager(robot)  # type: ignore[arg-type]
    robot.is_up = False
    for _ in range(3):
        manager._issue_control_command(*_turned_pose(40, antenna=1.0))
    robot.is_up = True
    for _ in range(300):
        manager._issue_control_command(*_turned_pose(40, antenna=1.0))
    _assert_no_jump(robot.poses)
    assert robot.pose[2] == math.radians(40) and not manager._is_catching_up


def test_a_hold_or_a_listening_change_while_catching_up_brings_no_jump() -> None:
    robot = _LinkedRobot()
    manager = MovementManager(robot)  # type: ignore[arg-type]
    clock = [100.0]
    manager._now = lambda: clock[0]  # type: ignore[method-assign]
    head, antennas, yaw = _turned_pose(60, antenna=1.0)
    manager.hold_pose(head, antennas, 0.1, body_yaw=yaw)
    robot.is_up = False
    for tick in range(900):
        if tick == 60:
            robot.is_up = True
            manager.adopt_client(MagicMock())
        if tick == 150:
            manager.hold_pose(head, antennas, 1.0, body_yaw=yaw)
        if tick == 200:
            manager.set_listening(True)
        if tick == 300:
            manager.release_hold()
        manager._poll_signals(clock[0])
        manager._update_primary_motion(clock[0])
        head_now, antennas_now, yaw_now = manager._get_primary_pose(clock[0])
        manager._issue_control_command(head_now, manager._calculate_blended_antennas(antennas_now), yaw_now)
        clock[0] += 1.0 / moves.CONTROL_LOOP_FREQUENCY_HZ
        if not manager._is_catching_up and tick > 60:
            break
    _assert_no_jump(robot.poses)


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.tuples(st.floats(-110, 100), st.floats(-3, 3), st.booleans(), st.integers(1, 25)), min_size=1, max_size=8
    )
)
def test_whatever_is_asked_while_catching_up_no_part_exceeds_its_speed(asked: list[tuple]) -> None:
    """Any targets, with the link failing and recovering between them."""
    robot = _LinkedRobot()
    manager = MovementManager(robot)  # type: ignore[arg-type]
    manager._start_from_present_pose()
    for yaw_degrees, antenna, is_up, ticks in asked:
        robot.is_up = is_up
        for _ in range(ticks):
            manager._issue_control_command(*_turned_pose(yaw_degrees, antenna))
            if not manager._is_catching_up:
                manager._start_from_present_pose()
    _assert_no_jump(robot.poses + [robot.pose])


def test_a_new_link_without_a_readable_pose_does_not_end_the_control_loop() -> None:
    manager = MovementManager(_robot())
    manager.current_robot.get_current_head_pose.side_effect = AssertionError("No head pose received yet.")
    adopted = manager.adopt_client(MagicMock())
    manager._poll_signals(manager._now())
    assert adopted.is_set()
