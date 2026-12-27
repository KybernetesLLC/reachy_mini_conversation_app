"""The checks the app makes on the folders its settings name, when it starts."""

from pathlib import Path

import pytest

import reachy_mini_conversation_app.config as config_mod
from profile_files import write_profile
from reachy_mini_conversation_app import profile_store, prompts


def test_config_raises_on_external_profile_name_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Config should fail fast when external/built-in profile names collide."""
    external_profiles = tmp_path / "external_profiles"
    write_profile("default", external_profiles / "default", "External default.", [])

    monkeypatch.setenv("REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY", str(external_profiles))

    with pytest.raises(RuntimeError, match="Ambiguous profile names"):
        config_mod.Config()


def test_config_raises_on_external_tool_name_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Config should fail fast when external/built-in tool names collide."""
    external_tools = tmp_path / "external_tools"
    external_tools.mkdir(parents=True)
    (external_tools / "move_head.py").write_text(
        "# collision with built-in move_head tool\n", encoding="utf-8"
    )

    monkeypatch.setenv("REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY", str(external_tools))

    with pytest.raises(RuntimeError, match="Ambiguous tool names"):
        config_mod.Config()


def test_config_raises_when_selected_external_profile_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Config should fail fast when selected profile is absent from external root."""
    external_profiles = tmp_path / "external_profiles"
    external_profiles.mkdir(parents=True)

    monkeypatch.setenv("REACHY_MINI_CUSTOM_PROFILE", "missing_profile")
    monkeypatch.setenv("REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY", str(external_profiles))

    with pytest.raises(RuntimeError, match="Selected profile 'missing_profile' was not found"):
        config_mod.Config()


def test_config_allows_packaged_default_with_external_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The canonical default should not require an external profile copy."""
    external_profiles = tmp_path / "external_profiles"
    external_profiles.mkdir()

    monkeypatch.setenv("REACHY_MINI_CUSTOM_PROFILE", "default")
    monkeypatch.setenv("REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY", str(external_profiles))

    configured = config_mod.Config()

    assert configured.REACHY_MINI_CUSTOM_PROFILE == "default"
    assert not (external_profiles / "default").exists()


def test_the_app_names_read_and_change_its_one_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """The functions the app imports from config act on the config object it imports."""
    monkeypatch.setattr(config_mod.config, "HF_TOKEN", None)
    monkeypatch.setenv("HF_TOKEN", "a-token")
    config_mod.refresh_runtime_config_from_env()
    assert config_mod.config.HF_TOKEN == "a-token"
    monkeypatch.setattr(config_mod.config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config_mod.config, "HF_REALTIME_WS_URL", "ws://service:9000")
    assert config_mod.get_hf_connection_selection().mode == "local"
    assert config_mod.has_hf_realtime_target()


def test_the_app_names_read_the_profile_its_config_selects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The instructions, the voice and the tools' profile follow the app's config object."""
    write_profile("rover", tmp_path / "rover", "Be a rover.", [], voice="Ryan")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "rover")
    assert prompts.get_profile_instructions() == "Be a rover."
    assert prompts.get_session_voice() == "Ryan"
    assert profile_store.read_profile("rover").voice == "Ryan"
    assert profile_store.read_packaged_default_profile().instructions != "Be a rover."
