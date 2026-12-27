"""Write a profile document into a test's profile folder (the app itself only reads profiles)."""

import json
import os
from collections.abc import Iterable
from pathlib import Path

from reachy_mini_conversation_app.profile_store import normalize_tool_names

PROFILE_FILENAME = "profile.md"
PROFILE_SCHEMA_VERSION = 1
_FRONT_MATTER_DELIMITER = "+++"


def write_profile(
    profile_name: str,
    profile_directory: Path,
    instructions: str,
    default_tools: Iterable[str],
    *,
    voice: str | None = None,
    greeting: str | None = None,
    hidden: bool = False,
    overwrite: bool = True,
) -> Path:
    """Atomically write one declarative profile document."""
    if not instructions.strip():
        raise ValueError(f"Profile {profile_name!r} must have non-empty instructions.")
    lines = [
        _FRONT_MATTER_DELIMITER,
        f"schema_version = {PROFILE_SCHEMA_VERSION}",
    ]
    if hidden:
        lines.append("hidden = true")
    if voice and voice.strip():
        lines.append(f"voice = {json.dumps(voice.strip(), ensure_ascii=False)}")
    if greeting and greeting.strip():
        lines.append(f"greeting = {json.dumps(greeting.strip(), ensure_ascii=False)}")
    lines.extend(
        [
            "default_tools = [",
            *[f"  {json.dumps(name)}," for name in normalize_tool_names(default_tools)],
            "]",
        ]
    )
    lines.extend([_FRONT_MATTER_DELIMITER, "", instructions.strip(), ""])
    profile_directory.mkdir(parents=True, exist_ok=True)
    profile_path = profile_directory / PROFILE_FILENAME
    if profile_path.exists() and not overwrite:
        raise FileExistsError(f"Profile {profile_name!r} already exists.")
    temporary_path = profile_path.with_name(f".{profile_path.name}.{os.getpid()}.tmp")
    try:
        temporary_path.write_text(
            "\n".join(lines),
            encoding="utf-8",
        )
        temporary_path.replace(profile_path)
    finally:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
    return profile_path
