"""The app's settings: the .env file, then the speech service's settings, then the tool folders.

The .env file is loaded when this module is imported, before anything reads the environment. The
one `config` is made right after it, and the names below are its methods.
"""

import logging
import os
import re
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from reachy_mini_conversation_app.service_settings import (
    HF_AVAILABLE_VOICES,
    HF_DEFAULTS,
    HF_DEPLOYED_CONNECTION_MODE,
    HF_LOCAL_CONNECTION_MODE,
    HF_REALTIME_CONNECTION_MODE_ENV,
    HF_REALTIME_WS_URL_ENV,
    REALTIME_TRANSCRIPTION_LANGUAGE_ENV,
    HFBackendDefaults,
    HFConnectionSelection,
    HFRealtimeURLParts,
    ServiceSettings,
    get_available_voices,
    get_default_voice,
    parse_hf_realtime_url,
)

__all__ = [
    "DEFAULT_PROFILES_DIRECTORY",
    "HF_AVAILABLE_VOICES",
    "HF_DEFAULTS",
    "HF_DEPLOYED_CONNECTION_MODE",
    "HF_LOCAL_CONNECTION_MODE",
    "HF_REALTIME_CONNECTION_MODE_ENV",
    "HF_REALTIME_WS_URL_ENV",
    "REALTIME_TRANSCRIPTION_LANGUAGE_ENV",
    "Config",
    "HFBackendDefaults",
    "HFConnectionSelection",
    "HFRealtimeURLParts",
    "config",
    "excluded_tools",
    "get_available_voices",
    "get_default_voice",
    "get_hf_connection_selection",
    "get_hf_direct_ws_url",
    "get_hf_session_url",
    "has_hf_realtime_target",
    "list_tool_module_names",
    "parse_hf_realtime_url",
    "refresh_runtime_config_from_env",
    "set_custom_profile",
]

PROJECT_ROOT = Path(__file__).parents[2].resolve()
DEFAULT_PROFILES_DIRECTORY = PROJECT_ROOT / "profiles"

logger = logging.getLogger(__name__)


def excluded_tools() -> frozenset[str]:
    """Read REACHY_MINI_EXCLUDED_TOOLS: tool names never registered, comma-separated.

    System tools can be excluded too.
    """
    raw = os.getenv("REACHY_MINI_EXCLUDED_TOOLS", "")
    return frozenset(name.strip() for name in raw.split(",") if name.strip())


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a boolean environment flag.

    Accepted truthy values: 1, true, yes, on
    Accepted falsy values: 0, false, no, off
    """
    raw = os.getenv(name)
    if raw is None:
        return default

    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False

    logger.warning("Invalid boolean value for %s=%r, using default=%s", name, raw, default)
    return default


def _collect_profile_names(profiles_root: Path) -> set[str]:
    """Return declarative profile names from a profiles root directory."""
    if not profiles_root.exists() or not profiles_root.is_dir():
        return set()
    return {
        path.name
        for path in profiles_root.iterdir()
        if path.is_dir() and (path / "profile.md").is_file()
    }


def list_tool_module_names(tools_root: Path | None) -> list[str]:
    """Return valid importable tool module names from a directory."""
    if tools_root is None or not tools_root.is_dir():
        return []

    ignored = {"__init__", "core_tools"}
    tool_names: list[str] = []
    try:
        for tool_file in tools_root.glob("*.py"):
            if (
                not tool_file.is_file()
                or tool_file.stem in ignored
                or tool_file.name.startswith("_")
            ):
                continue
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tool_file.stem) is None:
                logger.warning("Skipping tool module with invalid name: %s", tool_file)
                continue
            tool_names.append(tool_file.stem)
    except OSError as exc:
        logger.warning("Failed to list tool modules in %s: %s", tools_root, exc)
    return sorted(tool_names)


def _raise_on_name_collisions(
    *,
    label: str,
    external_root: Path,
    internal_root: Path,
    external_names: set[str],
    internal_names: set[str],
) -> None:
    """Raise with a clear message when external/internal names collide."""
    collisions = sorted(external_names & internal_names)
    if not collisions:
        return

    raise RuntimeError(
        f"Config.__init__(): Ambiguous {label} names found in both external and built-in "
        f"libraries: {collisions}. "
        f"External {label} root: {external_root}. Built-in {label} root: {internal_root}. "
        f"Please rename the conflicting external {label}(s) to continue."
    )


_skip_dotenv = _env_flag("REACHY_MINI_SKIP_DOTENV", default=False)

if _skip_dotenv:
    logger.info("Skipping .env loading because REACHY_MINI_SKIP_DOTENV is set")
else:
    # Locate .env file (search upward from current working directory)
    dotenv_path = find_dotenv(usecwd=True)

    if dotenv_path:
        # Load .env and override environment variables
        load_dotenv(dotenv_path=dotenv_path, override=True)
        logger.info("Configuration loaded from %s", dotenv_path)
    else:
        logger.warning("No .env file found, using environment variables")


class Config(ServiceSettings):
    """The speech service's settings, with the app's tool folders, checked as they are read."""

    def __init__(self) -> None:
        """Read the environment as it is now, and check the folders it names.

        Raises:
            RuntimeError: The selected profile is not in the external folder, or a profile's or a
                tool's name is in both the external and the built-in folder.
        """
        super().__init__(DEFAULT_PROFILES_DIRECTORY)
        external_tools_directory = os.getenv("REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY")
        self.TOOLS_DIRECTORY = Path(external_tools_directory) if external_tools_directory else None
        self.AUTOLOAD_EXTERNAL_TOOLS = _env_flag("AUTOLOAD_EXTERNAL_TOOLS", default=False)
        self.EXCLUDED_TOOLS = excluded_tools()
        logger.debug("Custom Profile: %s", self.REACHY_MINI_CUSTOM_PROFILE)
        self._check_folders()

    def resolve_profile_dir(self, profile: str) -> Path:
        """Return the directory a profile of this name is read from."""
        return self.PROFILES_DIRECTORY / profile

    def _check_folders(self) -> None:
        """Raise on a missing profile or a name in two folders, then log the folders in use."""
        if (
            self.REACHY_MINI_CUSTOM_PROFILE
            and self.REACHY_MINI_CUSTOM_PROFILE != "default"
            and self.PROFILES_DIRECTORY != DEFAULT_PROFILES_DIRECTORY
        ):
            selected_profile_path = self.PROFILES_DIRECTORY / self.REACHY_MINI_CUSTOM_PROFILE
            if not (selected_profile_path / "profile.md").is_file():
                available_profiles = sorted(_collect_profile_names(self.PROFILES_DIRECTORY))
                raise RuntimeError(
                    "Config.__init__(): Selected profile "
                    f"'{self.REACHY_MINI_CUSTOM_PROFILE}' was not found in external profiles root "
                    f"{self.PROFILES_DIRECTORY}. "
                    f"Available external profiles: {available_profiles}. "
                    "Either set 'REACHY_MINI_CUSTOM_PROFILE' to one of the available external "
                    "profiles or unset 'REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY' to use built-in "
                    "profiles."
                )

        if self.PROFILES_DIRECTORY != DEFAULT_PROFILES_DIRECTORY:
            external_profiles = _collect_profile_names(self.PROFILES_DIRECTORY)
            internal_profiles = _collect_profile_names(DEFAULT_PROFILES_DIRECTORY)
            _raise_on_name_collisions(
                label="profile",
                external_root=self.PROFILES_DIRECTORY,
                internal_root=DEFAULT_PROFILES_DIRECTORY,
                external_names=external_profiles,
                internal_names=internal_profiles,
            )

        if self.TOOLS_DIRECTORY is not None:
            builtin_tools_root = Path(__file__).parent / "tools"
            external_tools = set(list_tool_module_names(self.TOOLS_DIRECTORY))
            internal_tools = set(list_tool_module_names(builtin_tools_root))
            _raise_on_name_collisions(
                label="tool",
                external_root=self.TOOLS_DIRECTORY,
                internal_root=builtin_tools_root,
                external_names=external_tools,
                internal_names=internal_tools,
            )

        if self.PROFILES_DIRECTORY != DEFAULT_PROFILES_DIRECTORY:
            logger.warning(
                "Environment variable 'REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY' is set. "
                "Profiles will be loaded from %s.",
                self.PROFILES_DIRECTORY,
            )
        else:
            logger.info(
                "'REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY' is not set. "
                "Using built-in profiles from %s.",
                DEFAULT_PROFILES_DIRECTORY,
            )

        if self.TOOLS_DIRECTORY is not None:
            logger.warning(
                "Environment variable 'REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY' is set. "
                "External tools will be loaded from %s.",
                self.TOOLS_DIRECTORY,
            )
        else:
            logger.info(
                "'REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY' is not set. "
                "Using built-in shared tools only."
            )


config = Config()

refresh_runtime_config_from_env = config.reread_environment
set_custom_profile = config.select_profile
get_hf_session_url = config.session_url
get_hf_direct_ws_url = config.direct_ws_url
get_hf_connection_selection = config.connection_selection
has_hf_realtime_target = config.has_target
