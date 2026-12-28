"""His instructions' texts, under the app's names; reachy_companion.speech.profile has the code."""

from reachy_companion.speech.profile import (
    COMPANION_MEMORY_ENV,
    THOUGHT_MEMORY_ENV,
    read_session_block,
)

from reachy_mini_conversation_app.profile_store import reader

__all__ = [
    "COMPANION_MEMORY_ENV",
    "THOUGHT_MEMORY_ENV",
    "get_profile_instructions",
    "get_session_voice",
    "get_thought_instructions",
    "read_session_block",
]

get_profile_instructions = reader.instructions
get_thought_instructions = reader.thought_instructions
get_session_voice = reader.voice
