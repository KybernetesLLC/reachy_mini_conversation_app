"""The checks the app makes on the folders its settings name, when it starts."""

from pathlib import Path

import pytest

import reachy_mini_conversation_app.config as config_mod
from profile_files import write_profile
from reachy_mini_conversation_app import profile_store, prompts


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


def test_a_selected_profile_that_is_missing_does_not_stop_the_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The settings are read; the reader of his profile gives the baseline and logs the fault."""
    monkeypatch.setenv("REACHY_MINI_CUSTOM_PROFILE", "missing_profile")
    monkeypatch.setenv("REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY", str(tmp_path / "nowhere"))

    assert config_mod.Config().REACHY_MINI_CUSTOM_PROFILE == "missing_profile"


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
