"""The contract of a realtime backend, which moved to the companion's `reachy_companion.speech.speech_ports`."""

from reachy_companion.speech.speech_ports import (
    AudioFrame,
    ConversationHandler,
    HandlerOutput,
    QueueItem,
    drop_pending_responses,
)

__all__ = [
    "AudioFrame",
    "ConversationHandler",
    "HandlerOutput",
    "QueueItem",
    "drop_pending_responses",
]
