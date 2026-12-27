"""His instructions' texts, under the app's names; reachy_companion.speech.profile has the code."""

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.profile import (
    COMPANION_MEMORY_ENV,
    THOUGHT_MEMORY_ENV,
    ProfileReader,
    read_session_block,
)

__all__ = [
    "COMPANION_MEMORY_ENV",
    "THOUGHT_MEMORY_ENV",
    "get_profile_instructions",
    "get_session_voice",
    "get_thought_instructions",
    "read_session_block",
]

_reader = ProfileReader(config)
get_profile_instructions = _reader.instructions
get_thought_instructions = _reader.thought_instructions
get_session_voice = _reader.voice
