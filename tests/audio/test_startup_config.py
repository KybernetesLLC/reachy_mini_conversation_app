"""The app's startup config of the audio processor: its settings choose the profile.

The startup parameters and their overrides are the companion's, and its tests are
`tests/test_audio_startup.py` there.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from reachy_mini_conversation_app import config as config_mod
from reachy_mini_conversation_app.audio.startup_config import (
    AUDIO_STARTUP_CONFIG,
    apply_audio_startup_config,
)


class FakeAudio:
    """Fake SDK audio wrapper."""

    def __init__(self) -> None:
        """Initialize the fake audio wrapper."""
        self.calls: list[tuple[object, bool, float]] = []

    def apply_audio_config(
        self, config: object, *, verify: bool = True, write_settle_seconds: float = 0.1
    ) -> bool:
        """Record SDK audio config calls."""
        self.calls.append((config, verify, write_settle_seconds))
        return True


def _applied(audio: FakeAudio) -> dict[str, tuple]:
    ((config, _, _),) = audio.calls
    return {name: values for name, values in config}


def test_the_active_profiles_audio_file_is_found_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "companion").mkdir()
    (tmp_path / "companion" / "audio.toml").write_text("PP_AGCMAXGAIN = 30\n")
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "companion")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    audio = FakeAudio()
    robot = SimpleNamespace(media=SimpleNamespace(audio=audio))

    apply_audio_startup_config(robot)

    assert _applied(audio)["PP_AGCMAXGAIN"] == (30.0,)


def test_no_audio_file_means_pollens_tuning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "companion")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    audio = FakeAudio()
    apply_audio_startup_config(SimpleNamespace(media=SimpleNamespace(audio=audio)))
    assert _applied(audio) == dict(AUDIO_STARTUP_CONFIG)
