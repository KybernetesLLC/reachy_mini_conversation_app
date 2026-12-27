"""His profile, under the app's names; reachy_companion.speech.profile has the code."""

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.profile import (
    DEFAULT_PROFILE_NAME,
    ProfileDefinition,
    ProfileFormatError,
    ProfileReader,
    canonical_profile_name,
    normalize_tool_names,
    read_profile_from_directory,
)

__all__ = [
    "DEFAULT_PROFILE_NAME",
    "ProfileDefinition",
    "ProfileFormatError",
    "canonical_profile_name",
    "normalize_tool_names",
    "read_packaged_default_profile",
    "read_profile",
    "read_profile_from_directory",
]

_reader = ProfileReader(config)
read_profile = _reader.read
read_packaged_default_profile = _reader.read_built_in_default
