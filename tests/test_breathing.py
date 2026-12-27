"""His idle breathing: the ease into it, the turns during it, and what his mood changes."""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import pairwise

import numpy as np
import pytest
from reachy_mini.utils import create_head_pose

from movement_support import pitched, yaw_of
from reachy_mini_conversation_app.movement import breathing
from reachy_mini_conversation_app.movement.breathing import BreathingMove

LEVEL_HEAD = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
# The supervisor's folded pose (body/pose_targets.py).
FOLDED_HEAD = create_head_pose(
    x=-0.021, y=0, z=-0.044, roll=0, pitch=0.426, yaw=0, degrees=False, mm=False
)
FOLDED_ANTENNAS = (-3.05, 3.05)
STEP_SECONDS = 0.02


def _breather() -> BreathingMove:
    """Return breathing whose ease, from level to level, lasts its first second."""
    return BreathingMove(LEVEL_HEAD, (0.0, 0.0), ease_seconds=1.0)


def _z_and_pitch(move: BreathingMove, t: float) -> tuple[float, float]:
    head, _, _ = move.evaluate(t)
    return float(head[2, 3]), float(-math.asin(head[2, 0]))  # pitch is positive downward


def _z(move: BreathingMove, t: float) -> float:
    return _z_and_pitch(move, t)[0]


def _pitch(move: BreathingMove, t: float) -> float:
    return _z_and_pitch(move, t)[1]


def _right_antenna(move: BreathingMove, t: float) -> float:
    return float(move.evaluate(t)[1][0])


def _series(
    read: Callable[[BreathingMove, float], float], move: BreathingMove, start: float, end: float
) -> list[float]:
    """Return what `read` gives at each step from `start` to `end`."""
    return [read(move, float(t)) for t in np.arange(start, end + 1e-9, STEP_SECONDS)]


def _largest_step(values: list[float]) -> float:
    return max(abs(after - before) for before, after in pairwise(values))


# The ease into it


def test_breathing_move_interpolates_then_breathes() -> None:
    move = BreathingMove(LEVEL_HEAD, (0.3, -0.3), ease_seconds=1.0)

    _, antennas_at_start, yaw_at_start = move.evaluate(0.0)
    _, antennas_later, yaw_later = move.evaluate(5.0)

    np.testing.assert_allclose(antennas_at_start, [0.3, -0.3])
    assert antennas_later.shape == (2,)
    assert yaw_at_start == yaw_later == 0.0


def test_the_ease_out_of_the_fold_is_slow_and_ends_inside_the_settle() -> None:
    """The supervisor ignores the antennas for 3 s, and breathing begins 0.3 s into them."""
    move = BreathingMove(FOLDED_HEAD, FOLDED_ANTENNAS)
    assert 2.0 <= move.ease_seconds <= 2.5


def test_a_short_ease_keeps_the_old_one_second() -> None:
    move = BreathingMove(LEVEL_HEAD, (-0.3, 0.3))
    assert move.ease_seconds == pytest.approx(1.0)


def test_the_ease_starts_and_ends_at_rest() -> None:
    move = BreathingMove(FOLDED_HEAD, FOLDED_ANTENNAS)
    end = move.ease_seconds
    step = end / 100

    start_left = move.evaluate(0.0)[1][1]
    early_left = move.evaluate(step)[1][1]
    late_left = move.evaluate(end - step)[1][1]
    just_before_end = move.evaluate(end - 1e-9)[1]
    at_end = move.evaluate(end)[1]

    # A straight line would have covered 1% of the way; a minimum-jerk one covers about 0.001%.
    assert abs(early_left - start_left) < 0.001 * abs(start_left)
    assert abs(at_end[1] - late_left) < 0.001
    np.testing.assert_allclose(at_end, just_before_end, atol=1e-6)


def test_breathing_restarts_without_a_nod_when_the_resting_pitch_is_nonzero() -> None:
    move = BreathingMove(pitched(0.04), (0.0, 0.0), ease_seconds=1.0)
    move.pitch_offset = 0.04

    pitches = _series(_pitch, move, 0.0, 8.0)

    assert all(after >= before - 1e-9 for before, after in pairwise(pitches))
    assert min(pitches) == pytest.approx(0.04, abs=1e-6)


# The body's yaw


def test_breathing_holds_the_body_where_it_began() -> None:
    start = create_head_pose(0, 0, 0, 0, 0, 0.4, degrees=False)
    move = BreathingMove(start, (-0.1745, 0.1745), body_yaw=0.4)

    head_at_start, _, yaw_at_start = move.evaluate(0.0)
    head_later, _, yaw_later = move.evaluate(5.0)

    np.testing.assert_allclose(head_at_start, start, atol=1e-9)
    assert yaw_at_start == pytest.approx(0.4)
    assert yaw_later == pytest.approx(0.4)
    assert yaw_of(head_later) == pytest.approx(0.4)


def test_a_turn_while_breathing_is_min_jerk_and_ends_on_target() -> None:
    move = BreathingMove(LEVEL_HEAD, (-0.1745, 0.1745))
    move.turn_body(0.6, 2.0, 3.0)

    assert move.evaluate(3.0)[2] == pytest.approx(0.0)
    assert move.evaluate(3.2)[2] < 0.6 * 0.1  # slower than a straight line at the start
    assert move.evaluate(4.0)[2] == pytest.approx(0.3)  # half way at half time
    assert move.evaluate(5.0)[2] == pytest.approx(0.6)
    head, _, yaw = move.evaluate(60.0)
    assert yaw == pytest.approx(0.6)
    assert yaw_of(head) == pytest.approx(0.6)


def test_a_new_turn_starts_from_where_the_body_is() -> None:
    move = BreathingMove(LEVEL_HEAD, (-0.1745, 0.1745))
    move.turn_body(0.6, 2.0, 0.0)
    move.turn_body(-0.2, 2.0, 1.0)

    assert move.evaluate(1.0)[2] == pytest.approx(0.3)
    assert move.evaluate(3.0)[2] == pytest.approx(-0.2)


# The breath, and his mood's part in it


def test_the_idle_sway_is_calm() -> None:
    assert pytest.approx(math.radians(5.0)) == breathing.ANTENNA_SWAY_RADIANS
    assert pytest.approx(0.25) == breathing.ANTENNA_SWAY_RATE_HZ
    assert pytest.approx(0.003) == breathing.BREATH_DEPTH_METRES


def test_breathing_defaults_reproduce_the_unscaled_motion() -> None:
    move = _breather()
    assert (move.rate_scale, move.depth_scale, move.pitch_offset) == (1.0, 1.0, 0.0)
    for t in (1.0, 3.7, 12.5, 12.6, 40.0, 91.3):
        head, antennas, _ = move.evaluate(t)
        breathed = t - 1.0
        assert head[2, 3] == pytest.approx(0.003 * math.sin(2 * math.pi * 0.1 * breathed), abs=1e-9)
        sway = math.radians(5.0) * math.sin(2 * math.pi * 0.25 * breathed)
        np.testing.assert_allclose(antennas, [sway, -sway], atol=1e-9)
        assert _pitch(_breather(), t) == pytest.approx(0.0, abs=1e-12)


def test_breathing_depth_and_rate_scale_the_motion() -> None:
    deep = _breather()
    deep.depth_scale = 1.3
    assert _z(deep, 1.0 + 2.5) == pytest.approx(0.003 * 1.3, rel=1e-6)  # the breath's peak

    fast = _breather()
    fast.rate_scale = 1.3
    z_after_two_seconds = _series(_z, fast, 1.0 + STEP_SECONDS, 3.0)[-1]
    expected = 0.003 * math.sin(2 * math.pi * 0.1 * 1.3 * 2.0)
    assert z_after_two_seconds == pytest.approx(expected, abs=1e-5)


def test_breathing_depth_scales_the_antenna_sway() -> None:
    move = _breather()
    move.depth_scale = 1.3
    peak = 1.0 + 1.0  # a quarter of the 0.25 Hz sway after the ease
    assert _right_antenna(move, peak) == pytest.approx(math.radians(5.0) * 1.3, rel=1e-6)


@pytest.mark.parametrize("rate, allowed_share", [(0.7, 1.0), (1.3, 1.3)])
def test_breathing_phase_is_continuous_when_the_rate_changes_mid_cycle(
    rate: float, allowed_share: float
) -> None:
    plain = _series(_z, _breather(), 1.0, 61.0)
    move = _breather()
    before = _series(_z, move, 1.0, 30.3)
    move.rate_scale = rate
    after = _series(_z, move, 30.32, 61.0)

    assert _largest_step(before + after) <= _largest_step(plain) * allowed_share * 1.01


def test_breathing_antennas_are_continuous_when_the_rate_changes_mid_cycle() -> None:
    plain = _series(_right_antenna, _breather(), 1.0, 61.0)
    move = _breather()
    before = _series(_right_antenna, move, 1.0, 30.3)
    move.rate_scale = 0.7
    after = _series(_right_antenna, move, 30.32, 61.0)

    assert _largest_step(before + after) <= _largest_step(plain) * 1.01


def test_breathing_pitch_offset_eases_in_over_about_two_seconds() -> None:
    move = _breather()
    move.evaluate(0.5)  # under way when his mood asks for a new resting pitch
    move.pitch_offset = 0.04

    pitches = _series(_pitch, move, 1.0, 8.0)

    assert pitches[0] < 0.004
    assert _largest_step(pitches) < 0.002
    assert 0.8 * 0.04 < pitches[int(2.0 / STEP_SECONDS)] < 0.99 * 0.04
    assert pitches[-1] == pytest.approx(0.04, abs=1e-3)


def test_breathing_pitch_ease_starts_from_rest() -> None:
    move = _breather()
    move.evaluate(0.5)
    move.pitch_offset = 0.05

    pitches = _series(_pitch, move, 1.0, 1.06)

    assert pitches[1] - pitches[0] < 0.05 / 0.7 * STEP_SECONDS * 0.2  # well under full speed


@pytest.mark.parametrize("peak", [2.5, 1.0])  # of the breath's rise, of the antennas' sway
@pytest.mark.parametrize("depth_before, depth_after", [(0.7, 1.3), (1.3, 0.7)])
def test_a_depth_change_near_a_peak_moves_no_further_than_the_default_motion_per_tick(
    depth_before: float, depth_after: float, peak: float
) -> None:
    changes_at = 1.0 + 20.0 + peak
    for read, one_step_jump in ((_z, 0.0003), (_right_antenna, 0.01)):
        plain = _series(read, _breather(), 1.0, 31.0)
        move = _breather()
        move.depth_scale = depth_before
        before = _series(read, move, 1.0, changes_at - STEP_SECONDS)
        move.depth_scale = depth_after
        after = _series(read, move, changes_at, 31.0)

        largest = _largest_step(before + after)
        assert largest <= _largest_step(plain) * 1.3 * 1.01
        assert largest < one_step_jump
