"""Tests for reading instance-local personality tool selections."""

import json
from pathlib import Path

import pytest

import reachy_mini_conversation_app.profile_store as profile_store_mod
from reachy_mini_conversation_app.config import config
from profile_files import write_profile
from reachy_mini_conversation_app.profile_toolsets import (
    read_profile_toolsets,
    read_profile_tool_names,
    get_profile_toolsets_path,
    read_profile_tool_override,
)


SPACE_ALIAS = "example_search_tool"
TOOL_NAME = f"{SPACE_ALIAS}__search_web"


@pytest.fixture
def configured_profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Configure two strict profile documents and return their instance path."""
    instance_path = tmp_path / "instance"
    profiles_root = tmp_path / "profiles"
    write_profile("default", profiles_root / "default", "Default profile.", ["dance", TOOL_NAME])
    write_profile(
        "guide",
        profiles_root / "guide",
        "Guide profile.",
        ["camera", TOOL_NAME, "other_space__lookup"],
    )
    monkeypatch.setattr(config, "INSTANCE_PATH", instance_path)
    monkeypatch.setattr(config, "PROFILES_DIRECTORY", profiles_root)
    monkeypatch.setattr(profile_store_mod, "DEFAULT_PROFILES_DIRECTORY", profiles_root)
    return instance_path


def _write_overrides(instance_path: Path, profiles: dict[str, list[str]]) -> Path:
    path = get_profile_toolsets_path(instance_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "profiles": profiles}), encoding="utf-8")
    return path


def test_a_profile_without_an_override_has_its_authored_tools(configured_profiles: Path) -> None:
    """With no override file, the authored defaults apply."""
    instance_path = configured_profiles
    assert read_profile_tool_names("guide", instance_path) == ["camera", TOOL_NAME, "other_space__lookup"]
    assert read_profile_tool_override("guide", instance_path) is None
    assert not get_profile_toolsets_path(instance_path).exists()


def test_an_override_replaces_the_authored_defaults_and_may_be_empty(configured_profiles: Path) -> None:
    """An explicit override is normalised; an empty one means no tools."""
    instance_path = configured_profiles
    _write_overrides(instance_path, {"guide": [" camera ", "# disabled", "", "camera", "other_space__lookup"]})
    assert read_profile_tool_override("guide", instance_path) == ["camera", "other_space__lookup"]
    assert read_profile_tool_names("guide", instance_path) == ["camera", "other_space__lookup"]

    _write_overrides(instance_path, {"guide": []})
    assert read_profile_tool_override("guide", instance_path) == []
    assert read_profile_tool_names("guide", instance_path) == []


def test_default_profile_uses_canonical_storage_key(configured_profiles: Path) -> None:
    """An empty runtime selection reads the canonical default override."""
    instance_path = configured_profiles
    _write_overrides(instance_path, {"default": ["dance"]})

    assert read_profile_tool_override(None, instance_path) == ["dance"]
    assert read_profile_toolsets(instance_path).profiles == {"default": ["dance"]}
