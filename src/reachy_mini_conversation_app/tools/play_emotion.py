"""The play_emotion tool, which moved to the companion's `reachy_companion.conversation_tools.play_emotion`.

The library of recorded emotions is the companion's `reachy_companion.body.movement.emotion_library`.
"""

from reachy_companion.body.movement.dance_moves import EmotionQueueMove
from reachy_companion.body.movement.emotion_library import (
    EMOTION_INTENTS,
    emotions_library,
    random_curated_emotion,
    resolve_emotion_name,
)
from reachy_companion.conversation_tools.play_emotion import PlayEmotion

# The library imports with the movement code now, so it is always there.
EMOTION_AVAILABLE = True

__all__ = [
    "EMOTION_AVAILABLE",
    "EMOTION_INTENTS",
    "EmotionQueueMove",
    "PlayEmotion",
    "emotions_library",
    "random_curated_emotion",
    "resolve_emotion_name",
]
