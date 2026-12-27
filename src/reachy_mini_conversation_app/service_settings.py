"""The speech service's settings, read from the environment (CONTEXT.md, Speech service).

`ServiceSettings` holds what the environment said when it was made, or when it was last asked to
read again. It says where the service is, how to reach it, and which profile he speaks with.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit, urlunsplit

logger = logging.getLogger(__name__)

HF_REALTIME_CONNECTION_MODE_ENV = "HF_REALTIME_CONNECTION_MODE"
HF_REALTIME_WS_URL_ENV = "HF_REALTIME_WS_URL"
REALTIME_TRANSCRIPTION_LANGUAGE_ENV = "REALTIME_TRANSCRIPTION_LANGUAGE"
CUSTOM_PROFILE_ENV = "REACHY_MINI_CUSTOM_PROFILE"
EXTERNAL_PROFILES_DIRECTORY_ENV = "REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY"

HF_LOCAL_CONNECTION_MODE = "local"
HF_DEPLOYED_CONNECTION_MODE = "deployed"
DEFAULT_TRANSCRIPTION_LANGUAGE = "en"

# The voices the deployed speech service offers (Qwen3-TTS CustomVoice).
HF_AVAILABLE_VOICES: tuple[str, ...] = (
    "Aiden",
    "Ryan",
    "Dylan",
    "Eric",
    "Ono_Anna",
    "Serena",
    "Sohee",
    "Uncle_Fu",
    "Vivian",
)


@dataclass(frozen=True)
class HFBackendDefaults:
    """What the speech service's settings are when the environment names none.

    Attributes:
        connection_mode: How the service is reached: through the proxy, or at a URL of its own.
        session_url: The proxy that hands out a session. It forwards to the current allocator, so
            a change of allocator needs no release. No setting replaces it: a service of one's own
            is named with the local mode and HF_REALTIME_WS_URL.
        voice: The voice when his profile names none.
        direct_port: The port of a direct URL that names none.
    """

    connection_mode: str = HF_DEPLOYED_CONNECTION_MODE
    session_url: str = "https://pollen-robotics-reachy-mini-realtime-url.hf.space/session"
    voice: str = "Aiden"
    direct_port: int = 8765


HF_DEFAULTS = HFBackendDefaults()


@dataclass(frozen=True)
class HFConnectionSelection:
    """The connection mode in use, and whether the settings name a service for it."""

    mode: str
    has_target: bool
    session_url: str | None = None


@dataclass(frozen=True)
class HFRealtimeURLParts:
    """A direct URL of the speech service, as the client that connects to it needs its parts."""

    base_url: str
    websocket_base_url: str
    connect_query: dict[str, str]
    host: str | None
    port: int | None
    has_realtime_path: bool


class ServiceSettings:
    """The settings of the speech service and of his profile, under their environment names.

    Everything is read when the object is made. After that only `reread_environment` and
    `select_profile` change them, and the profiles directory is never read again.

    Attributes:
        built_in_profiles_directory: Where the profiles that come with the program are.
        PROFILES_DIRECTORY: Where the profile he speaks with is looked for.
        REACHY_MINI_CUSTOM_PROFILE: The selected profile's name; None selects the default.
        HF_REALTIME_CONNECTION_MODE: "local" or "deployed".
        HF_REALTIME_SESSION_URL: The proxy that hands out a session.
        HF_REALTIME_WS_URL: The direct URL, for the local mode.
        REALTIME_TRANSCRIPTION_LANGUAGE: The language speech is transcribed in.
        HF_TOKEN: The Hugging Face token; None leaves the client to its stored login.
    """

    HF_REALTIME_CONNECTION_MODE: str
    HF_REALTIME_SESSION_URL: str
    HF_REALTIME_WS_URL: str | None
    REALTIME_TRANSCRIPTION_LANGUAGE: str
    HF_TOKEN: str | None
    REACHY_MINI_CUSTOM_PROFILE: str | None
    PROFILES_DIRECTORY: Path

    def __init__(self, built_in_profiles_directory: Path) -> None:
        """Read the environment as it is now."""
        self.built_in_profiles_directory = built_in_profiles_directory
        self.reread_environment()
        logger.debug(
            "HF mode: %s, HF session URL set: %s, HF direct URL set: %s",
            self.HF_REALTIME_CONNECTION_MODE,
            self.session_url() is not None,
            self.direct_ws_url() is not None,
        )
        external_directory = os.getenv(EXTERNAL_PROFILES_DIRECTORY_ENV)
        self.PROFILES_DIRECTORY = (
            Path(external_directory) if external_directory else built_in_profiles_directory
        )

    def reread_environment(self) -> None:
        """Take the service's settings and the selected profile from the environment again."""
        self.HF_REALTIME_CONNECTION_MODE = (
            _known_connection_mode(os.getenv(HF_REALTIME_CONNECTION_MODE_ENV))
            or HF_DEFAULTS.connection_mode
        )
        self.HF_REALTIME_SESSION_URL = HF_DEFAULTS.session_url
        self.HF_REALTIME_WS_URL = os.getenv(HF_REALTIME_WS_URL_ENV)
        language = os.getenv(REALTIME_TRANSCRIPTION_LANGUAGE_ENV, "").strip()
        self.REALTIME_TRANSCRIPTION_LANGUAGE = language or DEFAULT_TRANSCRIPTION_LANGUAGE
        self.HF_TOKEN = os.getenv("HF_TOKEN")
        self.REACHY_MINI_CUSTOM_PROFILE = os.getenv(CUSTOM_PROFILE_ENV)

    def select_profile(self, profile: str | None) -> None:
        """Select a profile here and in the environment; None or "" clears the selection there."""
        if profile:
            os.environ[CUSTOM_PROFILE_ENV] = profile
        else:
            os.environ.pop(CUSTOM_PROFILE_ENV, None)
        self.REACHY_MINI_CUSTOM_PROFILE = profile

    def session_url(self) -> str | None:
        """Return the proxy's URL, or None when it is blank."""
        return _set_or_none(self.HF_REALTIME_SESSION_URL)

    def direct_ws_url(self) -> str | None:
        """Return the direct URL, or None when it is unset or blank."""
        return _set_or_none(self.HF_REALTIME_WS_URL)

    def connection_selection(self) -> HFConnectionSelection:
        """Return the connection mode and whether its URL is set.

        Raises:
            RuntimeError: The mode is blank or unknown.
        """
        mode = _known_connection_mode(self.HF_REALTIME_CONNECTION_MODE)
        if mode is None:
            raise RuntimeError(
                f"{HF_REALTIME_CONNECTION_MODE_ENV} must be set to local or deployed."
            )
        session_url = self.session_url()
        target = self.direct_ws_url() if mode == HF_LOCAL_CONNECTION_MODE else session_url
        return HFConnectionSelection(mode, has_target=bool(target), session_url=session_url)

    def has_target(self) -> bool:
        """Return whether the settings name a service for the mode in use.

        Raises:
            RuntimeError: As `connection_selection` raises.
        """
        return self.connection_selection().has_target


def _known_connection_mode(value: str | None) -> str | None:
    """Return the mode in lower case, or None when it is blank or unknown; unknown warns."""
    mode = (value or "").strip().lower()
    if not mode:
        return None
    if mode not in {HF_LOCAL_CONNECTION_MODE, HF_DEPLOYED_CONNECTION_MODE}:
        logger.warning(
            "Invalid %s=%r. Expected local or deployed.", HF_REALTIME_CONNECTION_MODE_ENV, value
        )
        return None
    return mode


def _set_or_none(value: str | None) -> str | None:
    """Return the value stripped, or None when it is unset or blank."""
    return (value or "").strip() or None


def get_available_voices() -> list[str]:
    """Return the names of the voices the speech service offers."""
    return list(HF_AVAILABLE_VOICES)


def get_default_voice() -> str:
    """Return the voice he has when his profile names none."""
    return HF_DEFAULTS.voice


def parse_hf_realtime_url(realtime_url: str) -> HFRealtimeURLParts:
    """Split a direct URL into the endpoints the client connects to.

    The path's last "/realtime" and the query's "model" are left out: the client adds its own.

    Raises:
        ValueError: The scheme is none of ws, wss, http and https.
    """
    parsed = urlsplit(realtime_url)
    scheme = parsed.scheme.lower()
    if scheme not in {"ws", "wss", "http", "https"}:
        raise ValueError(
            "Expected Hugging Face realtime URL to start with ws://, wss://, http://, or https://, "
            f"got: {realtime_url}"
        )
    path = parsed.path.rstrip("/")
    base_path = path.removesuffix("/realtime")
    is_secure = scheme in {"wss", "https"}
    http_scheme, websocket_scheme = ("https", "wss") if is_secure else ("http", "ws")
    query = parse_qsl(parsed.query, keep_blank_values=True)
    return HFRealtimeURLParts(
        base_url=urlunsplit((http_scheme, parsed.netloc, base_path, "", "")),
        websocket_base_url=urlunsplit((websocket_scheme, parsed.netloc, base_path, "", "")),
        connect_query={key: value for key, value in query if key != "model"},
        host=parsed.hostname,
        port=parsed.port or HF_DEFAULTS.direct_port,
        has_realtime_path=base_path != path,
    )
