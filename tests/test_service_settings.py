"""What the speech service's settings are for an environment, and when they are read."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from reachy_mini_conversation_app import service_settings
from reachy_mini_conversation_app.service_settings import ServiceSettings, parse_hf_realtime_url

BUILT_IN = Path("/program/profiles")


@pytest.fixture(autouse=True)
def _empty_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """No setting comes from the machine the test runs on, and none outlives the test."""
    for name in (
        "HF_REALTIME_CONNECTION_MODE",
        "HF_REALTIME_WS_URL",
        "HF_TOKEN",
        "REALTIME_TRANSCRIPTION_LANGUAGE",
        "REACHY_MINI_CUSTOM_PROFILE",
        "REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY",
    ):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def test_an_empty_environment_gives_the_defaults() -> None:
    settings = ServiceSettings(BUILT_IN)
    assert settings.HF_REALTIME_CONNECTION_MODE == "deployed"
    assert settings.session_url() == (
        "https://pollen-robotics-reachy-mini-realtime-url.hf.space/session"
    )
    assert settings.direct_ws_url() is None
    assert settings.REALTIME_TRANSCRIPTION_LANGUAGE == "en"
    assert settings.HF_TOKEN is None
    assert settings.REACHY_MINI_CUSTOM_PROFILE is None
    assert BUILT_IN == settings.PROFILES_DIRECTORY


def test_the_environment_is_read_at_the_start_and_again_only_when_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY", "/his/profiles")
    settings = ServiceSettings(BUILT_IN)
    monkeypatch.setenv("HF_REALTIME_CONNECTION_MODE", " Local ")
    monkeypatch.setenv("HF_REALTIME_WS_URL", " ws://service:9000/v1/realtime ")
    monkeypatch.setenv("HF_TOKEN", "a-token")
    monkeypatch.setenv("REALTIME_TRANSCRIPTION_LANGUAGE", " fr ")
    monkeypatch.setenv("REACHY_MINI_CUSTOM_PROFILE", "companion")
    monkeypatch.setenv("REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY", "/another/place")
    assert settings.HF_TOKEN is None and not settings.direct_ws_url()

    settings.reread_environment()
    assert settings.HF_REALTIME_CONNECTION_MODE == "local"
    assert settings.direct_ws_url() == "ws://service:9000/v1/realtime"
    assert (settings.HF_TOKEN, settings.REALTIME_TRANSCRIPTION_LANGUAGE) == ("a-token", "fr")
    assert settings.REACHY_MINI_CUSTOM_PROFILE == "companion"
    assert str(settings.PROFILES_DIRECTORY) == "/his/profiles"


def test_an_unknown_mode_warns_and_is_the_default(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("HF_REALTIME_CONNECTION_MODE", "cloud")
    assert ServiceSettings(BUILT_IN).HF_REALTIME_CONNECTION_MODE == "deployed"
    assert caplog.messages == [
        "Invalid HF_REALTIME_CONNECTION_MODE='cloud'. Expected local or deployed."
    ]


def test_a_selected_profile_is_in_the_environment_too() -> None:
    settings = ServiceSettings(BUILT_IN)
    settings.select_profile("companion")
    assert settings.REACHY_MINI_CUSTOM_PROFILE == "companion"
    assert os.environ["REACHY_MINI_CUSTOM_PROFILE"] == "companion"
    settings.select_profile(None)
    assert settings.REACHY_MINI_CUSTOM_PROFILE is None
    assert "REACHY_MINI_CUSTOM_PROFILE" not in os.environ


@pytest.mark.parametrize(
    ("mode", "session_url", "direct_url", "has_target"),
    [
        ("local", "https://proxy.test/session", None, False),
        ("local", "", "ws://127.0.0.1:8765/v1/realtime", True),
        ("deployed", "https://proxy.test/session", None, True),
        ("deployed", "", "ws://127.0.0.1:8765/v1/realtime", False),
    ],
)
def test_the_mode_alone_decides_which_url_is_the_target(
    mode: str, session_url: str, direct_url: str | None, *, has_target: bool
) -> None:
    settings = ServiceSettings(BUILT_IN)
    settings.HF_REALTIME_CONNECTION_MODE = mode
    settings.HF_REALTIME_SESSION_URL = session_url
    settings.HF_REALTIME_WS_URL = direct_url
    selection = settings.connection_selection()
    assert (selection.mode, selection.has_target) == (mode, has_target)
    assert selection.session_url == (session_url or None)
    assert settings.has_target() is has_target


def test_a_blank_mode_is_refused_and_never_guessed() -> None:
    settings = ServiceSettings(BUILT_IN)
    settings.HF_REALTIME_CONNECTION_MODE = ""
    settings.HF_REALTIME_WS_URL = "ws://127.0.0.1:8765/v1/realtime"
    with pytest.raises(RuntimeError, match="HF_REALTIME_CONNECTION_MODE must be set"):
        settings.connection_selection()


def test_a_direct_url_is_split_into_the_clients_endpoints() -> None:
    secure = parse_hf_realtime_url("wss://service.test:9000/v1/realtime/?model=m&key=a&empty=")
    assert secure.base_url == "https://service.test:9000/v1"
    assert secure.websocket_base_url == "wss://service.test:9000/v1"
    assert secure.connect_query == {"key": "a", "empty": ""}
    assert (secure.host, secure.port, secure.has_realtime_path) == ("service.test", 9000, True)

    plain = parse_hf_realtime_url("http://service.test/v1")
    assert plain.websocket_base_url == "ws://service.test/v1"
    assert (plain.port, plain.has_realtime_path) == (8765, False)

    with pytest.raises(ValueError, match="to start with ws://"):
        parse_hf_realtime_url("service.test:9000")


def test_the_default_voice_is_one_the_service_offers() -> None:
    assert service_settings.get_default_voice() in service_settings.get_available_voices()
