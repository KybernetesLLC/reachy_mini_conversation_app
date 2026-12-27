"""His profile, and the memory blocks read beside it (CONTEXT.md, Instructions).

A profile is a folder with one profile.md: TOML front matter between two "+++" lines, then the
text of his instructions. `ProfileReader` reads the selected one, and the built-in default when the
selected one cannot be used. The session block and the thought block are files the supervisor
writes; the environment names them.
"""

from __future__ import annotations

import logging
import os
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reachy_companion.base.session_file import split_header

from reachy_mini_conversation_app.service_settings import ServiceSettings, get_default_voice

logger = logging.getLogger(__name__)

PROFILE_FILENAME = "profile.md"
PROFILE_SCHEMA_VERSION = 1
DEFAULT_PROFILE_NAME = "default"
FRONT_MATTER_DELIMITER = "+++"
PROFILE_METADATA_FIELDS = {"schema_version", "default_tools", "voice", "greeting", "hidden"}

# The file of the block a talk starts with.
COMPANION_MEMORY_ENV = "REACHY_COMPANION_SESSION_MEMORY"
# The file of the block a written reply to a thought starts with. Of the words spoken in the room,
# it has only the household's.
THOUGHT_MEMORY_ENV = "REACHY_COMPANION_THOUGHT_MEMORY"


class ProfileFormatError(ValueError):
    """A profile.md that cannot be read, or that is not in the profile's form."""


@dataclass(frozen=True)
class ProfileDefinition:
    """What a profile.md says.

    Attributes:
        instructions: The text of his instructions, never empty.
        default_tools: The tools he has with this profile, each named once, in the file's order.
        voice: His voice, or None when the profile names none.
        greeting: The opening the profile asks for, or None.
        hidden: Whether the profile is left out of a list to choose from.
    """

    instructions: str
    default_tools: tuple[str, ...]
    voice: str | None
    greeting: str | None
    hidden: bool


class ProfileReader:
    """Reads the profile the settings select, from disk at each call."""

    def __init__(self, settings: ServiceSettings) -> None:
        """Read through these settings, as they are at each call."""
        self._settings = settings

    def read(self, profile: str | None) -> ProfileDefinition:
        """Return the profile of this name; None, a blank name and "default" are the built-in one.

        Raises:
            FileNotFoundError: The profile has no profile.md.
            ProfileFormatError: Its profile.md cannot be read or is not in the profile's form.
        """
        name = canonical_profile_name(profile)
        if name == DEFAULT_PROFILE_NAME:
            return self.read_built_in_default()
        return read_profile_from_directory(name, self._settings.PROFILES_DIRECTORY / name)

    def read_built_in_default(self) -> ProfileDefinition:
        """Return the default profile that comes with the program.

        Raises:
            FileNotFoundError: As `read` raises.
            ProfileFormatError: As `read` raises.
        """
        directory = self._settings.built_in_profiles_directory / DEFAULT_PROFILE_NAME
        return read_profile_from_directory(DEFAULT_PROFILE_NAME, directory)

    def instructions(self) -> str:
        """Return the selected profile's instructions, or the built-in default's if it has none.

        Raises:
            RuntimeError: The default profile was needed and cannot be used.
        """
        selected = self._settings.REACHY_MINI_CUSTOM_PROFILE
        name = selected or DEFAULT_PROFILE_NAME
        try:
            return self.read(selected).instructions
        except (FileNotFoundError, ProfileFormatError) as exc:
            logger.warning("Failed to load profile %r: %s", name, exc)
            if name == DEFAULT_PROFILE_NAME:
                raise RuntimeError("Default profile has no usable instructions") from exc
        logger.warning(
            "Using bundled default instructions because profile %r is incomplete", selected
        )
        try:
            return self.read_built_in_default().instructions
        except (FileNotFoundError, ProfileFormatError) as exc:
            raise RuntimeError("Default profile has no usable instructions") from exc

    def thought_instructions(self) -> str:
        """Return the instructions of a written reply to a thought: the thought block, the profile.

        With no thought block the profile goes alone. The session's block never takes its place,
        because it has words that stay in the room.

        Raises:
            RuntimeError: As `instructions` raises.
        """
        instructions = self.instructions()
        block = _read_memory_file(THOUGHT_MEMORY_ENV)
        return f"{block}\n\n{instructions}" if block else instructions

    def voice(self, default: str | None = None) -> str:
        """Return the selected profile's voice.

        With no voice in the profile, or no usable profile, it is `default`; None asks for the
        speech service's default voice.
        """
        fallback = get_default_voice() if default is None else default
        try:
            return self.read(self._settings.REACHY_MINI_CUSTOM_PROFILE).voice or fallback
        except (FileNotFoundError, ProfileFormatError) as exc:
            logger.warning("Failed to load the active profile voice: %s", exc)
            return fallback


def canonical_profile_name(profile: str | None) -> str:
    """Return the profile's name stripped; no name, or a blank one, is the default's."""
    return (profile or "").strip() or DEFAULT_PROFILE_NAME


def read_profile_from_directory(profile_name: str, profile_directory: Path) -> ProfileDefinition:
    """Return the profile in this directory; the name is for the error alone.

    Raises:
        FileNotFoundError: The directory has no profile.md.
        ProfileFormatError: Its profile.md cannot be read or is not in the profile's form.
    """
    path = profile_directory / PROFILE_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"Profile {profile_name!r} has no {PROFILE_FILENAME} at {profile_directory}"
        )
    front_matter, body = _split_document(path)
    metadata = _parse_front_matter(front_matter, path)
    default_tools = _tool_names(metadata, path)
    is_hidden = metadata.get("hidden", False)
    if not isinstance(is_hidden, bool):
        raise ProfileFormatError(f"Invalid hidden flag in {path}: expected a boolean.")
    if not body:
        raise ProfileFormatError(f"Profile {path} has an empty instruction body.")
    return ProfileDefinition(
        instructions=body,
        default_tools=default_tools,
        voice=_optional_string(metadata, "voice", path),
        greeting=_optional_string(metadata, "greeting", path),
        hidden=is_hidden,
    )


def _split_document(path: Path) -> tuple[str, str]:
    """Return the text between the two "+++" lines, and the text after them stripped."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ProfileFormatError(f"Failed to read profile from {path}: {exc}") from exc
    delimiters = [
        index for index, line in enumerate(lines) if line.strip() == FRONT_MATTER_DELIMITER
    ]
    if not delimiters or delimiters[0] != 0:
        raise ProfileFormatError(
            f"Invalid profile {path}: expected TOML front matter starting with '+++'."
        )
    if len(delimiters) == 1:
        raise ProfileFormatError(
            f"Invalid profile {path}: missing closing '+++' front matter delimiter."
        )
    closing = delimiters[1]
    return "\n".join(lines[1:closing]), "\n".join(lines[closing + 1 :]).strip()


def _parse_front_matter(front_matter: str, path: Path) -> dict[str, Any]:
    """Return the front matter's fields: only known ones, of the one schema version."""
    try:
        metadata = tomllib.loads(front_matter)
    except tomllib.TOMLDecodeError as exc:
        raise ProfileFormatError(f"Invalid TOML front matter in {path}: {exc}") from exc
    unknown_fields = sorted(set(metadata) - PROFILE_METADATA_FIELDS)
    if unknown_fields:
        raise ProfileFormatError(
            f"Unknown profile metadata in {path}: {', '.join(unknown_fields)}."
        )
    version = metadata.get("schema_version")
    if not isinstance(version, int) or isinstance(version, bool):
        raise ProfileFormatError(f"Invalid schema_version in {path}: expected an integer.")
    if version != PROFILE_SCHEMA_VERSION:
        raise ProfileFormatError(
            f"Unsupported profile schema in {path}: expected version {PROFILE_SCHEMA_VERSION}."
        )
    return metadata


def _tool_names(metadata: dict[str, Any], path: Path) -> tuple[str, ...]:
    """Return the front matter's tool names, normalized."""
    names = metadata.get("default_tools")
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ProfileFormatError(f"Invalid default_tools in {path}: expected a list of strings.")
    return tuple(normalize_tool_names(names))


def normalize_tool_names(tool_names: Iterable[str]) -> list[str]:
    """Return the names stripped, each once, in order, without blanks and "#" lines."""
    names = (name.strip() for name in tool_names)
    return list(dict.fromkeys(name for name in names if name and not name.startswith("#")))


def _optional_string(metadata: dict[str, Any], field_name: str, path: Path) -> str | None:
    """Return a field's text stripped, or None when it is absent or blank."""
    value = metadata.get(field_name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ProfileFormatError(f"Invalid {field_name!r} in {path}: expected a string.")
    return value.strip() or None


def read_session_block() -> tuple[str, dict[str, Any]]:
    """Return the session block and its header's fields, as the file is now.

    With no file they are "" and {}. The block has every turn up to now, and S is in the header:
    a session that is just opening has been sent no parts yet.
    """
    return split_header(_read_memory_file(COMPANION_MEMORY_ENV))


def _read_memory_file(env_name: str) -> str:
    """Return the text of the file this environment variable names, or "" with none."""
    try:
        return Path(os.environ[env_name]).read_text(encoding="utf-8").strip()
    except (KeyError, OSError) as exc:
        logger.info("No companion memory block (%s): %s", env_name, exc)
        return ""
