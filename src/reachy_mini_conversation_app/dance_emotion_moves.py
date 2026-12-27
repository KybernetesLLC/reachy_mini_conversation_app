"""The dances and emotions, handed over from the companion under this module's old name."""

from reachy_companion.body.movement.dance_moves import (
    DanceQueueMove,
    EmotionQueueMove,
    GridDanceMove,
)
from reachy_companion.body.movement.queued_moves import GotoQueueMove

__all__ = ["DanceQueueMove", "EmotionQueueMove", "GotoQueueMove", "GridDanceMove"]
