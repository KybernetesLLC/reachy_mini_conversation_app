"""A broken selected profile must not stop the app from starting.

`core_tools.initialize_tools` still raises, so library callers keep a catchable
failure (see test_external_loading.py). The recovery policy lives in the app
layer, which migrates legacy profiles and degrades to the packaged default
instead of exiting.
"""

import importlib
import logging
import sys
from pathlib import Path

import pytest

import reachy_mini_conversation_app.config as config_mod
from profile_files import write_profile
from reachy_mini_conversation_app import app_lifecycle


def _reset_core_tools() -> None:
    """Drop the cached tool registry so each case reloads from its profile."""
    for module_name in list(sys.modules):
        if module_name.startswith(
            ("reachy_mini_conversation_app.tools.", "reachy_mini_conversation_app._external_tools.")
        ):
            sys.modules.pop(module_name, None)
    sys.modules.pop("reachy_mini_conversation_app.tools.core_tools", None)
    importlib.reload(app_lifecycle)


def _use_profile(monkeypatch: pytest.MonkeyPatch, profiles_root: Path, profile: str) -> None:
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", profile)
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", profiles_root)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)


@pytest.fixture(autouse=True)
def _isolate_tool_registry() -> None:
    _reset_core_tools()
    yield
    _reset_core_tools()


def test_malformed_profile_document_falls_back_to_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A profile.md that fails to parse must not be fatal."""
    profiles_root = tmp_path / "profiles"
    broken_profile = profiles_root / "broken_profile"
    broken_profile.mkdir(parents=True)
    (broken_profile / "profile.md").write_text("no front matter here", encoding="utf-8")

    _use_profile(monkeypatch, profiles_root, "broken_profile")

    abandoned = app_lifecycle.initialize_tools_with_default_fallback(
        None, logging.getLogger(__name__)
    )

    assert abandoned == "broken_profile"
    from reachy_mini_conversation_app.tools import core_tools

    assert core_tools.get_tools()


def test_readable_profile_is_left_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fallback must not disturb a profile that reads correctly."""
    profiles_root = tmp_path / "profiles"
    good_profile = profiles_root / "good_profile"
    write_profile("good_profile", good_profile, "sois utile", ["move_head"])

    _use_profile(monkeypatch, profiles_root, "good_profile")

    abandoned = app_lifecycle.initialize_tools_with_default_fallback(
        None, logging.getLogger(__name__)
    )

    assert abandoned is None
    assert config_mod.config.REACHY_MINI_CUSTOM_PROFILE == "good_profile"
    from reachy_mini_conversation_app.tools import core_tools

    assert "move_head" in core_tools.get_tools()


def test_failure_propagates_when_the_fallback_also_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the default profile cannot load either, the caller gets the error."""
    profiles_root = tmp_path / "profiles"
    broken_profile = profiles_root / "broken_profile"
    broken_profile.mkdir(parents=True)
    (broken_profile / "profile.md").write_text("no front matter here", encoding="utf-8")

    _use_profile(monkeypatch, profiles_root, "broken_profile")

    def _always_fails(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("tool registry is unusable")

    monkeypatch.setattr(app_lifecycle, "initialize_tools", _always_fails)

    with pytest.raises(RuntimeError, match="tool registry is unusable"):
        app_lifecycle.initialize_tools_with_default_fallback(None, logging.getLogger(__name__))


def test_default_profile_selection_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Already on the default profile, a failure propagates without a retry."""
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "default")

    calls: list[object] = []

    def _always_fails(*_args: object, **_kwargs: object) -> None:
        calls.append(object())
        raise RuntimeError("tool registry is unusable")

    monkeypatch.setattr(app_lifecycle, "initialize_tools", _always_fails)

    with pytest.raises(RuntimeError, match="tool registry is unusable"):
        app_lifecycle.initialize_tools_with_default_fallback(None, logging.getLogger(__name__))

    assert len(calls) == 1, "the default profile should not be retried against itself"
