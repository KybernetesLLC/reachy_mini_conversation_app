"""Body: his idle breathing, a slow rise and fall of the head with a sway of the antennas.

It eases from wherever he is to a level head, then breathes there. The body keeps the yaw it had
when breathing began, or turns smoothly when asked to, and the head faces the body's way. His mood
sets how fast and how deep he breathes and how high his head rests.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from reachy_mini.motion.move import Move
from reachy_mini.utils import create_head_pose
from reachy_mini.utils.interpolation import (
    InterpolationTechnique,
    linear_pose_interpolation,
    time_trajectory,
)

from reachy_mini_conversation_app.movement.full_body_pose import (
    EASE_ANTENNA_SPEED,
    EASE_HEAD_SPEED,
    EASE_HEAD_TURN_SPEED,
    level_head,
    turned,
)

BREATH_RATE_HZ = 0.1
BREATH_DEPTH_METRES = 3.0 / 1000.0
ANTENNA_SWAY_RATE_HZ = 0.25
ANTENNA_SWAY_RADIANS = np.deg2rad(5.0)
# Where the sway begins, so that the antennas do not jump when the ease ends.
_LEVEL_ANTENNAS = np.array([0.0, 0.0])

EASE_MIN_SECONDS = 1.0
# The supervisor ignores antenna readings for 3 s after it hands him to breathing, which begins
# about 0.3 s after that. A longer ease would still move the antennas when it starts to take their
# readings for presses.
EASE_MAX_SECONDS = 2.5

# Natural rate of the ease to a new resting pitch or depth: 95% of the way in about 2 s.
FEEL_EASE_RATE = 2.4  # radians a second

# His mood's breathing: the rate and depth as multiples of the plain breath's, and the resting
# head pitch in radians, positive downward.
BreathingFeel = tuple[float, float, float]
PLAIN_FEEL: BreathingFeel = (1.0, 1.0, 0.0)


class BreathingMove(Move):
    """An ease to a level head, then breathing without end.

    `evaluate` carries the breath from one call to the next: call it from one thread, with times
    that do not go backwards.

    Args:
        start_head: The head pose the ease starts from, in the world frame.
        start_antennas: The antennas it starts from, [right, left] radians.
        body_yaw: The body's yaw when breathing begins, radians.
        ease_seconds: How long the ease lasts; by default, as long as its distance needs.

    Attributes:
        rate_scale: How fast he breathes, as a multiple of the plain breath's rate.
        depth_scale: How deep he breathes, as a multiple of the plain breath's depth.
        pitch_offset: The resting head pitch, radians, positive downward.
        start_body_yaw: The body's yaw when breathing began, radians.
        ease_seconds: How long the ease to the level head lasts.
    """

    def __init__(
        self,
        start_head: NDArray[np.float64],
        start_antennas: Sequence[float],
        *,
        body_yaw: float = 0.0,
        ease_seconds: float | None = None,
    ) -> None:
        """Start from a pose; the class docstring gives the arguments."""
        self.rate_scale, self.depth_scale, self.pitch_offset = PLAIN_FEEL
        self.start_body_yaw = float(body_yaw)
        # The head's place on the body: the ease runs there, and the body's yaw is put back after.
        self._start_head = turned(np.asarray(start_head, dtype=np.float64), -self.start_body_yaw)
        self._start_antennas = np.array(start_antennas)
        if ease_seconds is None:
            ease_seconds = seconds_to_ease(
                self._start_head, self._start_antennas, level_head(), _LEVEL_ANTENNAS
            )
        self.ease_seconds = ease_seconds
        self._turn = _BodyTurn(self.start_body_yaw, self.start_body_yaw, 0.0, 1.0)
        # The resting head at the first evaluation. The ease ends on it, so breathing that begins
        # again with the head lowered does not lift it and nod.
        self._rest_head: NDArray[np.float64] | None = None
        self._pitch = _DampedEase(0.0)
        self._depth = _DampedEase(1.0)
        # Phases in cycles, added up step by step, so a change of rate never jumps the pose.
        self._breath_cycles = 0.0
        self._sway_cycles = 0.0
        self._breathed_until: float | None = None

    @property
    def duration(self) -> float:
        """Endless: breathing stops only when another move takes its place."""
        return math.inf

    def take_feel(self, feel: BreathingFeel) -> None:
        """Breathe as `feel` says from now on, eased in."""
        self.rate_scale, self.depth_scale, self.pitch_offset = feel

    def turn_body(self, yaw: float, seconds: float, t: float) -> None:
        """Turn the body, and the head with it, to `yaw`, starting from where it is at `t`.

        Args:
            yaw: The body yaw to turn to, radians.
            seconds: How long the turn takes.
            t: The move's own time at which the turn starts, seconds.
        """
        self._turn = _BodyTurn(self.body_yaw_at(t), float(yaw), float(t), max(float(seconds), 1e-3))

    def body_yaw_at(self, t: float) -> float:
        """Return the body's yaw at the move's own time `t`, radians."""
        return self._turn.yaw_at(t)

    def evaluate(self, t: float) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        """Return the head, antennas and body yaw at the move's own time `t`."""
        if self._rest_head is None:
            self._pitch = _DampedEase(float(self.pitch_offset))
            self._rest_head = _pitched_head(self._pitch.value)
        if t < self.ease_seconds:
            head, antennas = self._ease_to(self._rest_head, t / self.ease_seconds)
        else:
            self._advance_breath(t)
            head, antennas = self._breathe()
        yaw = self.body_yaw_at(t)
        return turned(head, yaw), antennas, yaw

    def _ease_to(
        self, rest_head: NDArray[np.float64], time_share: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the head on the body and the antennas, on a minimum-jerk way to the rest."""
        share = time_trajectory(time_share, InterpolationTechnique.MIN_JERK)
        head: NDArray[np.float64] = linear_pose_interpolation(self._start_head, rest_head, share)
        antennas = (1 - share) * self._start_antennas + share * _LEVEL_ANTENNAS
        return head, antennas.astype(np.float64)

    def _advance_breath(self, t: float) -> None:
        """Carry the phases, the pitch and the depth on to the move's own time `t`."""
        if self._breathed_until is None:
            breathed_seconds = t - self.ease_seconds
            self._breath_cycles = BREATH_RATE_HZ * breathed_seconds
            self._sway_cycles = ANTENNA_SWAY_RATE_HZ * breathed_seconds
            self._depth = _DampedEase(float(self.depth_scale))
        else:
            step_seconds = max(0.0, t - self._breathed_until)
            rate = float(self.rate_scale)
            self._breath_cycles += BREATH_RATE_HZ * rate * step_seconds
            self._sway_cycles += ANTENNA_SWAY_RATE_HZ * rate * step_seconds
            self._pitch.step(float(self.pitch_offset), step_seconds)
            self._depth.step(float(self.depth_scale), step_seconds)
        self._breathed_until = t

    def _breathe(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the head on the body and the antennas at this point of the breath."""
        depth = self._depth.value
        rise = BREATH_DEPTH_METRES * depth * np.sin(2 * np.pi * self._breath_cycles)
        sway = ANTENNA_SWAY_RADIANS * depth * np.sin(2 * np.pi * self._sway_cycles)
        return _pitched_head(self._pitch.value, rise), np.array([sway, -sway], dtype=np.float64)


def _pitched_head(pitch: float, rise_metres: float = 0.0) -> NDArray[np.float64]:
    """Return a head facing front, pitched by `pitch` radians and raised by `rise_metres`."""
    head: NDArray[np.float64] = create_head_pose(
        0, 0, rise_metres, 0, pitch, 0, degrees=False, mm=False
    )
    return head


def seconds_to_ease(
    start_head: NDArray[np.float64],
    start_antennas: NDArray[np.float64],
    end_head: NDArray[np.float64],
    end_antennas: NDArray[np.float64],
) -> float:
    """Return how long an ease from one pose to another takes, by the part with the most to do."""
    antenna_distance = float(np.max(np.abs(end_antennas - start_antennas)))
    head_distance = float(np.linalg.norm(end_head[:3, 3] - start_head[:3, 3]))
    relative = start_head[:3, :3].T @ end_head[:3, :3]
    # A rotation by an angle a has the trace 1 + 2 cos(a).
    head_turn = float(np.arccos(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)))
    seconds = max(
        EASE_MIN_SECONDS,
        antenna_distance / EASE_ANTENNA_SPEED,
        head_distance / EASE_HEAD_SPEED,
        head_turn / EASE_HEAD_TURN_SPEED,
    )
    return min(seconds, EASE_MAX_SECONDS)


@dataclass(frozen=True)
class _BodyTurn:
    """A minimum-jerk turn of the body, timed on the move's own time."""

    from_yaw: float  # radians
    to_yaw: float  # radians
    starts_at: float
    seconds: float

    def yaw_at(self, t: float) -> float:
        if t <= self.starts_at:
            return self.from_yaw
        share = min(1.0, (t - self.starts_at) / self.seconds)
        return self.from_yaw + (self.to_yaw - self.from_yaw) * time_trajectory(
            share, InterpolationTechnique.MIN_JERK
        )


class _DampedEase:
    """A value that eases to its target from rest, critically damped, so it never overshoots."""

    def __init__(self, value: float) -> None:
        self.value = value
        self._velocity = 0.0

    def step(self, target: float, seconds: float) -> None:
        """Move on by `seconds`.

        The exact solution of x'' = -2 w x' - w^2 (x - target) over the step, so the length of a
        step does not matter: with d = x - target and c = x' + w d,
        x = target + (d + c s) e^(-w s) and x' = (x' - w c s) e^(-w s).
        """
        decay = float(np.exp(-FEEL_EASE_RATE * seconds))
        distance = self.value - target
        c = self._velocity + FEEL_EASE_RATE * distance
        self.value = target + (distance + c * seconds) * decay
        self._velocity = (self._velocity - FEEL_EASE_RATE * c * seconds) * decay
