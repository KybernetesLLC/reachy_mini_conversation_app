"""Whatever is wrong with his profile, the app starts, and he has the companion's baseline."""

import importlib
import logging
import sys
from pathlib import Path
from types import ModuleType

import pytest
from reachy_companion.speech.profile import (
    BASELINE_DIRECTORY,
    BASELINE_PROFILE_NAME,
    read_profile_from_directory,
)

import reachy_mini_conversation_app.config as config_mod
from profile_files import write_profile
from reachy_mini_conversation_app import profile_store, prompts

BASELINE = read_profile_from_directory(BASELINE_PROFILE_NAME, BASELINE_DIRECTORY)
BROKEN = {
    "missing": None,
    "empty": "",
    "no instructions": "+++\nschema_version = 1\ndefault_tools = []\n+++\n",
    "damaged": "no front matter here",
}


def _forget_core_tools() -> None:
    for module_name in list(sys.modules):
        if module_name.startswith("reachy_mini_conversation_app.tools."):
            sys.modules.pop(module_name, None)


@pytest.fixture
def core_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The tools of an app that has just started, with the profile "his" selected."""
    monkeypatch.setenv("REACHY_MINI_CUSTOM_PROFILE", "his")
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "his")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)
    monkeypatch.setattr(profile_store.reader, "_logged_fault", None)
    _forget_core_tools()
    yield importlib.import_module("reachy_mini_conversation_app.tools.core_tools")
    _forget_core_tools()


def _write_broken(tmp_path: Path, document: str | None) -> None:
    folder = tmp_path / "his"
    folder.mkdir(exist_ok=True)
    (folder / "profile.md").unlink(missing_ok=True)
    if document is not None:
        (folder / "profile.md").write_text(document, encoding="utf-8")


def _told_tools(core_tools: ModuleType) -> list[str]:
    return [spec["name"] for spec in core_tools.get_tool_specs()]


def _errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.parametrize("document", BROKEN.values(), ids=BROKEN)
def test_a_broken_profile_at_the_start_gives_the_baseline_at_every_talk(
    tmp_path: Path, core_tools: ModuleType, caplog: pytest.LogCaptureFixture, document: str | None
) -> None:
    """A second read of the environment selects the same name, and the tools stay the baseline's."""
    _write_broken(tmp_path, document)
    core_tools.initialize_tools(None)
    for _talk in range(2):
        assert _told_tools(core_tools) == list(BASELINE.default_tools)
        assert prompts.get_profile_instructions() == BASELINE.instructions
        assert prompts.get_session_voice() == "Aiden"
        config_mod.refresh_runtime_config_from_env()
    assert config_mod.config.REACHY_MINI_CUSTOM_PROFILE == "his"
    (error,) = _errors(caplog)
    assert str(tmp_path / "his" / "profile.md") in error


def test_a_repaired_profile_gives_its_words_at_the_next_talk_and_its_tools_after_a_restart(
    tmp_path: Path, core_tools: ModuleType
) -> None:
    _write_broken(tmp_path, "")
    core_tools.initialize_tools(None)
    write_profile("his", tmp_path / "his", "Repaired.", ["move_head"])
    assert prompts.get_profile_instructions() == "Repaired."
    assert _told_tools(core_tools) == list(BASELINE.default_tools)
    core_tools.initialize_tools(None, force=True)
    assert _told_tools(core_tools) == ["move_head"]


def test_a_profile_that_breaks_between_two_talks_leaves_his_tools_and_gives_the_baselines_words(
    tmp_path: Path, core_tools: ModuleType, caplog: pytest.LogCaptureFixture
) -> None:
    write_profile("his", tmp_path / "his", "His own.", ["move_head"])
    core_tools.initialize_tools(None)
    assert prompts.get_profile_instructions() == "His own."
    _write_broken(tmp_path, "")
    assert prompts.get_profile_instructions() == BASELINE.instructions
    assert _told_tools(core_tools) == ["move_head"]
    assert len(_errors(caplog)) == 1


def test_a_baseline_that_cannot_be_loaded_stops_the_start(
    tmp_path: Path, core_tools: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_broken(tmp_path, None)
    monkeypatch.setattr(profile_store.reader, "_baseline_directory", tmp_path / "nowhere")
    with pytest.raises(RuntimeError, match="Failed to read tools for profile 'his'"):
        core_tools.initialize_tools(None)
