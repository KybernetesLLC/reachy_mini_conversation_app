"""Read instance-local tool selections for personality profiles."""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from reachy_mini_conversation_app.profile_store import (
    canonical_profile_name,
    normalize_tool_names,
    read_profile,
)

logger = logging.getLogger(__name__)

PROFILE_TOOLSETS_FILENAME = "profile_toolsets.json"
PROFILE_TOOLSETS_VERSION = 1
TERMINAL_EXTERNAL_CONTENT_DIRECTORY = Path("external_content")


@dataclass(frozen=True)
class ProfileToolsets:
    """Instance-local tool overrides keyed by canonical profile name."""

    profiles: dict[str, list[str]] = field(default_factory=dict)


def get_profile_toolsets_path(instance_path: str | Path | None) -> Path:
    """Return the profile-toolset settings path for the current mode."""
    if instance_path is not None:
        return Path(instance_path) / PROFILE_TOOLSETS_FILENAME
    return TERMINAL_EXTERNAL_CONTENT_DIRECTORY / PROFILE_TOOLSETS_FILENAME


def read_profile_toolsets(instance_path: str | Path | None) -> ProfileToolsets:
    """Read instance-local profile tool overrides."""
    settings_path = get_profile_toolsets_path(instance_path)
    if not settings_path.exists():
        return ProfileToolsets()

    try:
        payload: object = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Failed to read profile toolsets from {settings_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise RuntimeError(
            f"Invalid profile toolsets payload in {settings_path}: expected a JSON object."
        )
    version = payload.get("version")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version != PROFILE_TOOLSETS_VERSION
    ):
        raise RuntimeError(
            f"Unsupported profile toolsets version in {settings_path}: expected {PROFILE_TOOLSETS_VERSION}."
        )
    raw_profiles = payload.get("profiles", {})
    if not isinstance(raw_profiles, dict):
        raise RuntimeError(
            f"Invalid profile toolsets payload in {settings_path}: 'profiles' must be an object."
        )

    profiles: dict[str, list[str]] = {}
    for raw_profile, raw_tool_names in raw_profiles.items():
        if (
            not isinstance(raw_profile, str)
            or not isinstance(raw_tool_names, list)
            or not all(isinstance(tool_name, str) for tool_name in raw_tool_names)
        ):
            raise RuntimeError(
                f"Invalid profile toolsets entry in {settings_path}: profile names and tool lists must be strings."
            )
        profiles[canonical_profile_name(raw_profile)] = normalize_tool_names(raw_tool_names)
    return ProfileToolsets(profiles=profiles)


def read_profile_tool_override(
    profile: str | None,
    instance_path: str | Path | None,
) -> list[str] | None:
    """Return a profile override, distinguishing an empty override from none."""
    tool_names = read_profile_toolsets(instance_path).profiles.get(canonical_profile_name(profile))
    return list(tool_names) if tool_names is not None else None


def read_profile_default_tool_names(profile: str | None) -> list[str]:
    """Read a profile's authored tool defaults without applying an override."""
    return list(read_profile(profile).default_tools)


def read_profile_tool_names(
    profile: str | None,
    instance_path: str | Path | None,
) -> list[str]:
    """Read the effective enabled tools for a profile."""
    override = read_profile_tool_override(profile, instance_path)
    if override is not None:
        return override
    return read_profile_default_tool_names(profile)
