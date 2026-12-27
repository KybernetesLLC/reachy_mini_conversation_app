"""His profile, under the app's names; reachy_companion.speech.profile has the code."""

from reachy_companion.speech.profile import (
    BASELINE_PROFILE_NAME,
    ProfileDefinition,
    ProfileFormatError,
    ProfileReader,
    canonical_profile_name,
    normalize_tool_names,
    read_profile_from_directory,
)

from reachy_mini_conversation_app.config import config

__all__ = [
    "DEFAULT_PROFILE_NAME",
    "ProfileDefinition",
    "ProfileFormatError",
    "canonical_profile_name",
    "normalize_tool_names",
    "read_profile",
    "read_profile_from_directory",
    "reader",
]

# The app's only one: it logs a fault of his profile once, however many parts of the app read it.
reader = ProfileReader(config)
DEFAULT_PROFILE_NAME = BASELINE_PROFILE_NAME
read_profile = reader.read
