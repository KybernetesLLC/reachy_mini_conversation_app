import logging
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

from reachy_companion.conversation_tools.his_tools import his_tools
from reachy_companion.speech.tool import (
    Tool,
    ToolDependencies,
    ToolSpec,
)  # noqa: F401  (the app tools import these from here)
from reachy_companion.speech.tool_registry import ToolRegistry

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.profile_store import BASELINE_PROFILE_NAME, read_profile

logger = logging.getLogger(__name__)


_registry = ToolRegistry([])
_TOOLS_SIGNATURE: tuple[str, str, bool, str | None] | None = None
_TOOLS_INSTANCE_PATH: str | Path | None = None
_TOOLS_LOCK = threading.RLock()
# The model is told this tool after every other one, wherever the profile lists it:
# the order is part of what the model is sent.
# Keep: test_the_time_tool_is_told_after_the_autoloaded_tools.
_TOOL_TOLD_LAST = "pollen_robotics_reachy_mini_time_tool__get_time"


def _normalize_signature_path(value: str | Path | None) -> str | None:
    """Normalize a path-like value for registry invalidation."""
    if value is None:
        return None
    try:
        return str(Path(value).expanduser().resolve())
    except Exception:
        return str(value)


def _build_tool_registry(tools: list[Tool]) -> ToolRegistry:
    """Build the registry from the tools, failing if duplicate Tool.name values are detected."""
    excluded = sorted({tool.name for tool in tools} & config.EXCLUDED_TOOLS)
    if excluded:
        logger.info("REACHY_MINI_EXCLUDED_TOOLS: not registering %s", excluded)
    return ToolRegistry(tools, excluded_names=config.EXCLUDED_TOOLS)


def _tool_registry_signature(
    instance_path: str | Path | None,
) -> tuple[str, str, bool, str | None]:
    """Return the runtime inputs that determine the active tool registry."""
    return (
        config.REACHY_MINI_CUSTOM_PROFILE or "default",
        _normalize_signature_path(config.PROFILES_DIRECTORY) or "",
        bool(config.AUTOLOAD_EXTERNAL_TOOLS),
        _normalize_signature_path(instance_path),
    )


# Registry & specs (dynamic)
def _read_profile_tool_names(package_tool_names: Sequence[str]) -> list[str]:
    """Read enabled tool names from the active profile's effective toolset.

    With AUTOLOAD_EXTERNAL_TOOLS, the tools of `package_tool_names` that the profile does not
    list follow the profile's.
    """
    profile = config.REACHY_MINI_CUSTOM_PROFILE or BASELINE_PROFILE_NAME
    logger.info("Loading tools for profile: %s", profile)
    try:
        tool_names = list(read_profile(profile).default_tools)
    except (OSError, RuntimeError, ValueError) as exc:
        logger.error("Failed to read tools for profile %r: %s", profile, exc)
        raise RuntimeError(f"Failed to read tools for profile {profile!r}") from exc

    if config.AUTOLOAD_EXTERNAL_TOOLS:
        extra_tools = [name for name in package_tool_names if name not in tool_names]
        if extra_tools:
            tool_names.extend(extra_tools)
            logger.info(
                "AUTOLOAD_EXTERNAL_TOOLS enabled: added %d tool(s): %s",
                len(extra_tools),
                extra_tools,
            )

    tool_names.sort(key=lambda name: name == _TOOL_TOLD_LAST)
    logger.info("Found %d tools to load: %s", len(tool_names), tool_names)
    return tool_names


def _load_enabled_tools(tool_names: list[str], package_tools: Mapping[str, Tool]) -> list[Tool]:
    """Return the companion's tool of each name; a name it has no tool for is logged and skipped."""
    loaded_tools: list[Tool] = []
    for tool_name in tool_names:
        if tool_name in package_tools:
            loaded_tools.append(package_tools[tool_name])
            logger.info("✓ Loaded core tool: %s", tool_name)
        else:
            logger.warning("⚠️ Tool '%s' not found in the companion's tools", tool_name)
    return loaded_tools


def initialize_tools(instance_path: str | Path | None = None, *, force: bool = False) -> None:
    """Populate or refresh the active-profile tool registry.

    ``force`` rebuilds it even when the profile and settings are unchanged.
    """
    global _registry, _TOOLS_SIGNATURE, _TOOLS_INSTANCE_PATH

    with _TOOLS_LOCK:
        if instance_path is not None:
            _TOOLS_INSTANCE_PATH = instance_path
        effective_instance_path = _TOOLS_INSTANCE_PATH
        signature = _tool_registry_signature(effective_instance_path)

        if _TOOLS_SIGNATURE is not None and not force and signature == _TOOLS_SIGNATURE:
            logger.debug("Tools already initialized for active profile; skipping reinitialization.")
            return
        if _TOOLS_SIGNATURE is not None:
            logger.info("Reloading tool registry for active profile/configuration change.")

        package_tools = {tool.name: tool for tool in his_tools()}
        tool_names = _read_profile_tool_names(list(package_tools))
        registry = _build_tool_registry(_load_enabled_tools(tool_names, package_tools))
        _registry = registry
        _TOOLS_SIGNATURE = signature

        for tool_name, tool in registry.tools.items():
            logger.info("tool registered: %s - %s", tool_name, tool.description)


def get_registry() -> ToolRegistry:
    """Return the active-profile tool registry, loading it first if need be."""
    initialize_tools()
    with _TOOLS_LOCK:
        return _registry


def get_tool_specs(exclusion_list: list[str] | None = None) -> list[ToolSpec]:
    """Get tool specs, optionally excluding some tools."""
    return get_registry().specs(exclusion_list or [])


def get_tools() -> dict[str, Tool]:
    """Return a shallow snapshot of the active tool registry."""
    return dict(get_registry().tools)
