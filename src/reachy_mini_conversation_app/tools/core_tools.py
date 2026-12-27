import importlib
import importlib.util
import inspect
import logging
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType

from reachy_companion.conversation_tools.tool_list import his_tools
from reachy_companion.speech.tool import (
    Tool,
    ToolDependencies,
    ToolSpec,
)  # noqa: F401  (the app tools import these from here)
from reachy_companion.speech.tool_registry import ToolRegistry

from reachy_mini_conversation_app.config import config, list_tool_module_names
from reachy_mini_conversation_app.profile_store import DEFAULT_PROFILE_NAME, read_profile

logger = logging.getLogger(__name__)


class MissingToolFileError(FileNotFoundError):
    """Raised when a requested tool file is absent on disk."""


_registry = ToolRegistry([])
_TOOLS_SIGNATURE: tuple[str, str, str | None, bool, str | None] | None = None
_TOOLS_INSTANCE_PATH: str | Path | None = None
_LOADED_TOOL_CLASS_CACHE: dict[tuple[str, str], list[type[Tool]]] = {}
_TOOLS_LOCK = threading.RLock()
_EXTERNAL_TOOL_MODULE_NAMESPACE = "reachy_mini_conversation_app._external_tools"
# The model is told this tool after every other one, wherever the profile lists it:
# the order is part of what the model is sent.
# Keep: test_the_time_tool_is_told_after_the_autoloaded_tools.
_TOOL_TOLD_LAST = "pollen_robotics_reachy_mini_time_tool__get_time"


def _load_module_from_file(module_name: str, file_path: Path) -> ModuleType:
    """Load a Python module from a file path."""
    if not file_path.is_file():
        raise MissingToolFileError(f"tool file not found at {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if not (spec and spec.loader):
        raise ModuleNotFoundError(f"Cannot create spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        # Avoid leaving a partially initialised module registered on failure
        sys.modules.pop(module_name, None)
        raise
    return module


def _format_error(error: Exception) -> str:
    """Format an exception for logging."""
    if isinstance(error, FileNotFoundError):
        return f"Tool file not found: {error}"
    if isinstance(error, ModuleNotFoundError):
        return f"Missing dependency: {error}"
    if isinstance(error, ImportError):
        return f"Import error: {error}"
    return f"{type(error).__name__}: {error}"


def _normalize_signature_path(value: str | Path | None) -> str | None:
    """Normalize a path-like value for registry invalidation and cache keys."""
    if value is None:
        return None
    try:
        return str(Path(value).expanduser().resolve())
    except Exception:
        return str(value)


def _tool_classes_from_module(module: ModuleType) -> list[type[Tool]]:
    """Return auto-registerable Tool classes defined directly in module."""
    tool_classes: list[type[Tool]] = []
    seen_class_ids: set[int] = set()
    for value in vars(module).values():
        if not inspect.isclass(value) or value.__module__ != module.__name__:
            continue
        try:
            is_tool_class = issubclass(value, Tool)
        except TypeError:
            continue
        if (
            value is Tool
            or not is_tool_class
            or inspect.isabstract(value)
            or not value._auto_register
        ):
            continue
        cls_id = id(value)
        if cls_id in seen_class_ids:
            continue
        seen_class_ids.add(cls_id)
        tool_classes.append(value)
    return tool_classes


def _load_cached_tool_classes(
    cache_key: tuple[str, str],
    load_module: Callable[[], ModuleType],
) -> tuple[list[type[Tool]], bool]:
    """Load tool classes once per source and return whether the cache was reused."""
    cached_classes = _LOADED_TOOL_CLASS_CACHE.get(cache_key)
    if cached_classes is not None:
        return cached_classes, True

    module = load_module()
    tool_classes = _tool_classes_from_module(module)
    _LOADED_TOOL_CLASS_CACHE[cache_key] = tool_classes
    return tool_classes, False


def _try_load_tool_classes(
    tool_name: str,
    module_path: str,
    fallback_directory: Path | None,
    file_subpath: str,
) -> tuple[str, list[type[Tool]], bool]:
    """Try to load tool classes: first via importlib, then from a configured external file."""
    try:
        return (
            "module",
            *_load_cached_tool_classes(
                ("module", module_path),
                lambda: importlib.import_module(module_path),
            ),
        )
    except ModuleNotFoundError:
        if fallback_directory is None:
            raise
        tool_file = fallback_directory / file_subpath
        return (
            "file",
            *_load_cached_tool_classes(
                ("file", _normalize_signature_path(tool_file) or str(tool_file)),
                lambda: _load_module_from_file(
                    f"{_EXTERNAL_TOOL_MODULE_NAMESPACE}.{tool_name}", tool_file
                ),
            ),
        )


def _build_tool_registry(tools: list[Tool]) -> ToolRegistry:
    """Build the registry from the tools, failing if duplicate Tool.name values are detected."""
    excluded = sorted({tool.name for tool in tools} & config.EXCLUDED_TOOLS)
    if excluded:
        logger.info("REACHY_MINI_EXCLUDED_TOOLS: not registering %s", excluded)
    return ToolRegistry(tools, excluded_names=config.EXCLUDED_TOOLS)


def _tool_registry_signature(
    instance_path: str | Path | None,
) -> tuple[str, str, str | None, bool, str | None]:
    """Return the runtime inputs that determine the active tool registry."""
    return (
        config.REACHY_MINI_CUSTOM_PROFILE or "default",
        _normalize_signature_path(config.PROFILES_DIRECTORY) or "",
        _normalize_signature_path(config.TOOLS_DIRECTORY),
        bool(config.AUTOLOAD_EXTERNAL_TOOLS),
        _normalize_signature_path(instance_path),
    )


# Registry & specs (dynamic)
def _read_profile_tool_names(package_tool_names: Sequence[str]) -> list[str]:
    """Read enabled tool names from the active profile's effective toolset.

    With AUTOLOAD_EXTERNAL_TOOLS, the companion's tools in `package_tool_names` follow the
    profile's, and then the modules of the external tools folder.
    """
    profile = config.REACHY_MINI_CUSTOM_PROFILE or DEFAULT_PROFILE_NAME
    logger.info("Loading tools for profile: %s", profile)
    try:
        tool_names = list(read_profile(profile).default_tools)
    except (OSError, RuntimeError, ValueError) as exc:
        logger.error("Failed to read tools for profile %r: %s", profile, exc)
        raise RuntimeError(f"Failed to read tools for profile {profile!r}") from exc

    if config.AUTOLOAD_EXTERNAL_TOOLS:
        discovered_tools = [*package_tool_names, *list_tool_module_names(config.TOOLS_DIRECTORY)]
        extra_tools = [name for name in discovered_tools if name not in tool_names]
        if extra_tools:
            tool_names.extend(extra_tools)
            logger.info(
                "AUTOLOAD_EXTERNAL_TOOLS enabled: added %d external tool(s): %s",
                len(extra_tools),
                extra_tools,
            )

    tool_names.sort(key=lambda name: name == _TOOL_TOLD_LAST)
    logger.info("Found %d tools to load: %s", len(tool_names), tool_names)
    return tool_names


def _load_enabled_tools(tool_names: list[str], package_tools: Mapping[str, Tool]) -> list[Tool]:
    """Return the tool of each name: the companion's, or one loaded from a module."""
    loaded_tools: list[Tool] = []

    for tool_name in tool_names:
        if tool_name in package_tools:
            loaded_tools.append(package_tools[tool_name])
            logger.info("✓ Loaded core tool: %s", tool_name)
            continue
        shared_module_path = f"reachy_mini_conversation_app.tools.{tool_name}"
        try:
            source, tool_classes, reused_cache = _try_load_tool_classes(
                tool_name,
                module_path=shared_module_path,
                fallback_directory=config.TOOLS_DIRECTORY,
                file_subpath=f"{tool_name}.py",
            )
            loaded_tools.extend(tool_class() for tool_class in tool_classes)
            action = "Reused" if reused_cache else "Loaded"
            if source == "file":
                logger.info("✓ %s external tool: %s", action, tool_name)
            else:
                logger.info("✓ %s core tool: %s", action, tool_name)
        except (ModuleNotFoundError, FileNotFoundError):
            logger.warning("⚠️ Tool '%s' not found in shared or external tools", tool_name)
        except Exception as e:
            logger.error("❌ Failed to load tool '%s': %s", tool_name, _format_error(e))
            logger.error("  Module path: %s", shared_module_path)

    return loaded_tools


def initialize_tools(instance_path: str | Path | None = None, *, force: bool = False) -> None:
    """Populate or refresh the active-profile tool registry.

    When ``force`` is true, file-backed tools are re-executed, while importable
    tool modules still follow normal ``importlib``/``sys.modules`` caching.
    """
    global _registry, _TOOLS_SIGNATURE, _TOOLS_INSTANCE_PATH

    with _TOOLS_LOCK:
        if force:
            _LOADED_TOOL_CLASS_CACHE.clear()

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
