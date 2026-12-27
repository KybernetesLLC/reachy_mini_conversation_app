"""How a profile is read, and what he is told when it cannot be."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from reachy_mini_conversation_app.profile import (
    ProfileFormatError,
    ProfileReader,
    read_profile_from_directory,
    read_session_block,
)
from reachy_mini_conversation_app.service_settings import ServiceSettings

FRONT_MATTER = "schema_version = 1\ndefault_tools = []\n"


def _write_profile(profiles: Path, name: str, document: str) -> None:
    (profiles / name).mkdir(parents=True)
    (profiles / name / "profile.md").write_text(document, encoding="utf-8")


def _document(instructions: str, front_matter: str = FRONT_MATTER) -> str:
    return f"+++\n{front_matter}+++\n\n{instructions}\n"


@pytest.fixture
def settings(tmp_path: Path) -> ServiceSettings:
    """The settings of a program whose built-in default profile says "Built in."."""
    _write_profile(tmp_path / "built_in", "default", _document("Built in."))
    chosen = ServiceSettings(tmp_path / "built_in")
    chosen.PROFILES_DIRECTORY = tmp_path / "his"
    chosen.REACHY_MINI_CUSTOM_PROFILE = None
    return chosen


@pytest.fixture
def his_profiles(tmp_path: Path) -> Path:
    return tmp_path / "his"


def test_every_field_of_a_profile_is_read(tmp_path: Path) -> None:
    front_matter = (
        "schema_version = 1\n"
        'default_tools = ["dance", " dance ", "", "# off", "move_head"]\n'
        'voice = " Ono_Anna "\n'
        'greeting = "Open with a \\\\tiny greeting."\n'
        "hidden = true\n"
    )
    text = '# Role\n\n[not_an_include]\n+++\nSay "hello".'
    _write_profile(tmp_path, "guide", _document(text, front_matter))
    profile = read_profile_from_directory("guide", tmp_path / "guide")
    assert profile.instructions == text
    assert profile.default_tools == ("dance", "move_head")
    assert profile.voice == "Ono_Anna"
    assert profile.greeting == "Open with a \\tiny greeting."
    assert profile.hidden is True


@pytest.mark.parametrize(
    ("document", "error"),
    [
        ("", "expected TOML front matter"),
        ("Instructions only.\n", "expected TOML front matter"),
        ("+++\nschema_version = 1\n", "missing closing"),
        ("+++\nschema_version =\n+++\nText\n", "Invalid TOML front matter"),
        (_document("Text", "schema_version = 2\ndefault_tools = []\n"), "expected version 1"),
        (_document("Text", "schema_version = true\ndefault_tools = []\n"), "expected an integer"),
        (_document("Text", "schema_version = 1\ndefault_tools = 'dance'\n"), "a list of strings"),
        (_document("Text", FRONT_MATTER + "voiec = 'Aiden'\n"), "Unknown profile metadata"),
        (_document("Text", FRONT_MATTER + "voice = 1\n"), "Invalid 'voice'"),
        (_document("Text", FRONT_MATTER + "hidden = 'no'\n"), "Invalid hidden flag"),
        (_document(""), "empty instruction body"),
    ],
)
def test_a_document_not_in_the_profiles_form_is_refused(
    tmp_path: Path, document: str, error: str
) -> None:
    _write_profile(tmp_path, "broken", document)
    with pytest.raises(ProfileFormatError, match=error):
        read_profile_from_directory("broken", tmp_path / "broken")


def test_the_selected_profile_gives_his_instructions_and_voice(
    settings: ServiceSettings, his_profiles: Path
) -> None:
    front_matter = FRONT_MATTER + "voice = 'Ryan'\n"
    _write_profile(his_profiles, "companion", _document("His own.", front_matter))
    reader = ProfileReader(settings)
    assert (reader.instructions(), reader.voice()) == ("Built in.", "Aiden")
    settings.REACHY_MINI_CUSTOM_PROFILE = "companion"
    assert (reader.instructions(), reader.voice()) == ("His own.", "Ryan")


@pytest.mark.parametrize("document", [None, "", _document(""), "+++\nnot toml\n+++\nText\n"])
def test_a_selected_profile_that_cannot_be_used_gives_the_built_in_default(
    settings: ServiceSettings,
    his_profiles: Path,
    caplog: pytest.LogCaptureFixture,
    document: str | None,
) -> None:
    if document is not None:
        _write_profile(his_profiles, "companion", document)
    settings.REACHY_MINI_CUSTOM_PROFILE = "companion"
    reader = ProfileReader(settings)
    assert reader.instructions() == "Built in."
    loading, using = caplog.messages
    assert loading.startswith("Failed to load profile 'companion': ")
    assert using == "Using bundled default instructions because profile 'companion' is incomplete"
    assert reader.voice() == "Aiden"
    assert reader.voice("Ryan") == "Ryan"


def test_a_default_profile_that_cannot_be_used_is_an_error_with_no_second_try(
    settings: ServiceSettings, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "built_in" / "default" / "profile.md").unlink()
    settings.REACHY_MINI_CUSTOM_PROFILE = "default"
    with pytest.raises(RuntimeError, match="Default profile has no usable instructions"):
        ProfileReader(settings).instructions()
    assert len(caplog.messages) == 1


def test_the_session_block_is_read_with_its_header_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    block = tmp_path / "session-memory.md"
    monkeypatch.setenv("REACHY_COMPANION_SESSION_MEMORY", str(block))
    block.write_text('<!-- block {"top": 7} -->\n## Your memory\nThe plant is by the window.\n')
    assert read_session_block() == ("## Your memory\nThe plant is by the window.", {"top": 7})
    block.unlink()
    assert read_session_block() == ("", {})
    assert caplog.messages[0].startswith("No companion memory block (REACHY_COMPANION_SESSION_")


def test_a_thoughts_reply_has_the_thought_block_and_never_the_sessions(
    settings: ServiceSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, thought = tmp_path / "session-memory.md", tmp_path / "thought-memory.md"
    session.write_text("## Your memory\nSomeone: a guest's words\n")
    monkeypatch.setenv("REACHY_COMPANION_SESSION_MEMORY", str(session))
    monkeypatch.setenv("REACHY_COMPANION_THOUGHT_MEMORY", str(thought))
    reader = ProfileReader(settings)
    assert reader.thought_instructions() == "Built in."  # no file
    thought.write_text("  \n")
    assert reader.thought_instructions() == "Built in."  # an empty one
    thought.write_text("## Your memory\nMatt: hello\n")
    assert reader.thought_instructions() == "## Your memory\nMatt: hello\n\nBuilt in."
    monkeypatch.delenv("REACHY_COMPANION_THOUGHT_MEMORY")
    assert reader.thought_instructions() == "Built in."
