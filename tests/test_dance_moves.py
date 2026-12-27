"""The library's moves as moves the loop can play: the dances, a dance on the beat, the emotions."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from reachy_mini_dances_library.collection.dance import AVAILABLE_MOVES

from reachy_mini_conversation_app.movement.dance_moves import (
    DanceQueueMove,
    EmotionQueueMove,
    GridDanceMove,
)
from reachy_mini_conversation_app.movement.full_body_pose import level_head


def test_dance_queue_move_falls_back_to_neutral_on_error() -> None:
    move = DanceQueueMove("simple_nod")
    move.dance_move = MagicMock()
    move.dance_move.evaluate.side_effect = RuntimeError("boom")

    head, antennas, yaw = move.evaluate(0.5)

    np.testing.assert_array_equal(head, level_head())
    np.testing.assert_allclose(antennas, [0.0, 0.0])
    assert yaw == 0.0


def test_dance_queue_move_converts_tuple_antennas() -> None:
    move = DanceQueueMove("simple_nod")
    move.dance_move = MagicMock()
    move.dance_move.evaluate.return_value = (level_head(), (0.1, 0.2), 0.5)

    _, antennas, yaw = move.evaluate(0.0)

    assert isinstance(antennas, np.ndarray)
    np.testing.assert_allclose(antennas, [0.1, 0.2])
    assert yaw == 0.5


def test_a_dance_move_takes_its_tempo_beats_and_amplitude_and_leaves_the_library_alone() -> None:
    before = dict(AVAILABLE_MOVES["head_tilt_roll"][1])
    changed = [
        DanceQueueMove("head_tilt_roll", bpm=90.0, beats=8, amplitude=0.5, antennas=False)
        for _ in range(2)
    ]

    assert changed[0].duration == 8 * 60 / 90.0
    assert changed[0].dance_move.default_bpm == 90.0
    for move in changed:
        assert move.dance_move.move_params["amplitude_rad"] == before["amplitude_rad"] * 0.5
        assert move.dance_move.move_params["antenna_amplitude_rad"] == 0.0
    assert AVAILABLE_MOVES["head_tilt_roll"][1] == before
    plain = DanceQueueMove("head_tilt_roll")
    assert plain.dance_move.default_bpm == 114
    assert plain.ends_on_release is False


def test_a_still_antenna_dance_move_leaves_the_antennas_to_the_manager() -> None:
    move = DanceQueueMove("groovy_sway_and_roll", bpm=120.0, beats=4, antennas=False)
    for t in np.linspace(0.0, move.duration, 9):
        _, antennas, yaw = move.evaluate(float(t))
        assert antennas is None
        assert yaw == 0


class _Step:
    """A step of known length that reports where in it it was asked."""

    def __init__(self, name: str, seconds: float) -> None:
        self.name, self.duration = name, seconds

    def evaluate(self, t: float) -> tuple[str, float, None]:
        return self.name, t, None


def _grid_dance(now: float, at: float = 100.0) -> GridDanceMove:
    """Return a dance of 2 + 4 + 2 s on a grid of half a second, begun at `now`."""
    steps = [_Step("a", 2.0), _Step("b", 4.0), _Step("c", 2.0)]
    return GridDanceMove(steps, grid_at=at, period_s=0.5, clock=lambda: now)  # type: ignore[arg-type]


def test_a_grid_dance_starts_on_the_next_beat_and_each_step_on_its_own() -> None:
    move = _grid_dance(now=1000.2)
    assert move.duration == 0.5 + 8.0  # at most one beat's wait, until it is placed

    assert move.evaluate(0.0) == ("a", 0.0, None)  # the first step's opening pose
    assert move.wait_s == pytest.approx(0.3, abs=1e-9)
    assert move.duration == pytest.approx(8.3, abs=1e-9)
    assert move.evaluate(0.1) == ("a", 0.0, None)
    for t, step, step_time in ((1.3, "a", 1.0), (2.3, "b", 0.0), (7.8, "c", 1.5), (9.0, "c", 2.0)):
        name, asked_at, _ = move.evaluate(t)
        assert (name, asked_at) == (step, pytest.approx(step_time, abs=1e-9))


def test_a_grid_dance_on_a_beat_waits_nothing_and_the_grid_may_be_old() -> None:
    on_beat = _grid_dance(now=1000.0)
    on_beat.evaluate(0.0)
    assert on_beat.wait_s == pytest.approx(0.0, abs=1e-9)

    beat_to_come = _grid_dance(now=1000.2, at=1003.0)
    beat_to_come.evaluate(0.0)
    assert beat_to_come.wait_s == pytest.approx(0.3, abs=1e-9)


def test_a_grid_dance_first_evaluated_late_places_from_its_own_start() -> None:
    move = _grid_dance(now=1000.25)  # begun at 1000.2, first asked for a pose 0.05 s in
    assert move.evaluate(0.05) == ("a", 0.0, None)
    assert move.wait_s == pytest.approx(0.3, abs=1e-9)


def test_an_emotion_that_cannot_be_computed_gives_a_level_pose() -> None:
    recorded = MagicMock(duration=2.0)
    recorded.evaluate.side_effect = [(level_head(), (0.1, 0.2), 0.5), RuntimeError("boom")]
    move = EmotionQueueMove("glad", SimpleNamespace(get={"glad": recorded}.get))
    assert move.duration == 2.0

    np.testing.assert_allclose(move.evaluate(0.0)[1], [0.1, 0.2])
    head, antennas, yaw = move.evaluate(1.0)

    np.testing.assert_array_equal(head, level_head())
    np.testing.assert_array_equal(antennas, [0.0, 0.0])
    assert yaw == 0.0
