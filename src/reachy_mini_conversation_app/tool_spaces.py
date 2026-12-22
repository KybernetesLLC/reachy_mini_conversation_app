"""The bundled Pollen Space tool sources of the conversation app."""

import logging
from typing import Any
from collections import Counter
from dataclasses import field, dataclass
from urllib.parse import urlsplit
from collections.abc import Sequence

from huggingface_hub import get_token

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.mcp_client import (
    RemoteToolSpec,
    RemoteMcpToolClient,
    RemoteMcpServerConfig,
    apply_name_normalization,
    build_namespaced_tool_name,
)


logger = logging.getLogger(__name__)

# Bundled Pollen Spaces, so startup needs no Hugging Face discovery.
PREINSTALLED_TOOL_SPACE_SPECS = {
    "pollen-robotics/reachy-mini-search-tool": (
        RemoteToolSpec(
            server_alias="pollen_robotics_reachy_mini_search_tool",
            remote_name="reachy_mini_search_tool_search_web",
            namespaced_name=build_namespaced_tool_name(
                "pollen_robotics_reachy_mini_search_tool", "reachy_mini_search_tool_search_web"
            ),
            description=(
                "Search the web for current information and return a short list of results (title, snippet, url). "
                "Call this directly whenever the user asks to search, check the web, look something up, "
                "find today's events, or learn what is happening now. Do not just say you'll look it up."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                },
                "required": ["query"],
            },
        ),
    ),
    "pollen-robotics/reachy-mini-time-tool": (
        RemoteToolSpec(
            server_alias="pollen_robotics_reachy_mini_time_tool",
            remote_name="reachy_mini_time_tool_get_time",
            namespaced_name=build_namespaced_tool_name(
                "pollen_robotics_reachy_mini_time_tool", "reachy_mini_time_tool_get_time"
            ),
            description=(
                "Get the current date and time for an IANA timezone, and optionally the difference to a second timezone. "
                "Call this directly whenever the user asks what time it is or the time somewhere. Pass an IANA name like "
                "'Europe/Paris' or 'Asia/Tokyo' for a named place (derive it from the place), or leave the timezone empty "
                "for the user's own local time. Do not ask for their city and do not just say you'll check."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "default": "",
                        "description": "IANA timezone like 'Europe/Paris'. Empty resolves the user's local time.",
                    },
                    "compare_timezone": {
                        "type": "string",
                        "default": "",
                        "description": "Optional second IANA timezone to compare against.",
                    },
                },
                "required": [],
            },
        ),
    ),
    "pollen-robotics/reachy-mini-weather-tool": (
        RemoteToolSpec(
            server_alias="pollen_robotics_reachy_mini_weather_tool",
            remote_name="reachy_mini_weather_tool_get_weather",
            namespaced_name=build_namespaced_tool_name(
                "pollen_robotics_reachy_mini_weather_tool", "reachy_mini_weather_tool_get_weather"
            ),
            description=(
                "Get today's weather for a place: current conditions, high and low temperature, and rain chance. "
                "Call this directly whenever the user asks about the weather, forecast, or temperature for "
                "somewhere. Do not just say you'll check."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "Place name for the weather lookup."},
                },
                "required": ["location"],
            },
        ),
    ),
}


@dataclass(frozen=True)
class InstalledToolSpaceTool:
    """App-facing metadata for one remote tool exposed by an installed Space."""

    local_name: str
    client_tool_name: str
    remote_name: str
    description: str
    parameters_schema: dict[str, Any]


@dataclass(frozen=True)
class InstalledToolSpace:
    """Metadata for one Space and its discovered tools."""

    slug: str
    alias: str
    mcp_url: str
    private: bool
    tools: list[InstalledToolSpaceTool] = field(default_factory=list)


def bundled_tool_spaces() -> list[InstalledToolSpace]:
    """Return the bundled Pollen Spaces with their tools, built from the static specs."""
    spaces: list[InstalledToolSpace] = []
    for slug, remote_specs in PREINSTALLED_TOOL_SPACE_SPECS.items():
        alias = normalize_space_alias(slug)
        spaces.append(
            InstalledToolSpace(
                slug=slug,
                alias=alias,
                mcp_url=f"https://{slug.replace('/', '-')}.hf.space/gradio_api/mcp/",
                private=False,
                tools=_build_installed_tool_space_tools(slug=slug, alias=alias, remote_specs=list(remote_specs)),
            )
        )
    return spaces


def validate_space_mcp_url(mcp_url: str) -> str:
    """Validate a standard HTTPS MCP endpoint hosted by Hugging Face Spaces."""
    candidate = mcp_url.strip()
    try:
        parsed = urlsplit(candidate)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid Hugging Face Space MCP URL '{mcp_url}'.") from exc
    hostname = parsed.hostname or ""
    if (
        parsed.scheme != "https"
        or not hostname.endswith(".hf.space")
        or parsed.username is not None
        or parsed.password is not None
        or port not in {None, 443}
        or parsed.path != "/gradio_api/mcp/"
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"Invalid Hugging Face Space MCP URL '{mcp_url}'.")
    return candidate


def normalize_space_alias(slug: str) -> str:
    """Derive a local alias from a Space slug."""
    normalized = apply_name_normalization(slug)
    if not normalized:
        raise ValueError(f"Space slug '{slug}' cannot be normalized into a local alias.")
    if normalized[0].isdigit():
        normalized = f"space_{normalized}"
    return normalized


def _normalize_segment(value: str) -> str:
    normalized = apply_name_normalization(value)
    if not normalized:
        return "tool"
    if normalized[0].isdigit():
        normalized = f"tool_{normalized}"
    return normalized


def _clean_space_tool_name(slug: str, alias: str, remote_name: str) -> str:
    normalized_remote_name = _normalize_segment(remote_name)
    space_name = slug.split("/", maxsplit=1)[1]
    normalized_space_name = _normalize_segment(space_name)
    redundant_prefix = f"{normalized_space_name}_"

    if normalized_remote_name.startswith(redundant_prefix):
        cleaned_name = normalized_remote_name[len(redundant_prefix) :]
        if cleaned_name:
            return f"{alias}__{cleaned_name}"
    return f"{alias}__{normalized_remote_name}"


def _build_installed_tool_space_tools(
    *,
    slug: str,
    alias: str,
    remote_specs: Sequence[RemoteToolSpec],
) -> list[InstalledToolSpaceTool]:
    cleaned_names = [_clean_space_tool_name(slug, alias, spec.remote_name) for spec in remote_specs]
    collisions = {name for name, count in Counter(cleaned_names).items() if count > 1}

    tools: list[InstalledToolSpaceTool] = []
    for remote_spec, cleaned_name in zip(remote_specs, cleaned_names, strict=True):
        local_name = remote_spec.namespaced_name if cleaned_name in collisions else cleaned_name
        tools.append(
            InstalledToolSpaceTool(
                local_name=local_name,
                client_tool_name=remote_spec.namespaced_name,
                remote_name=remote_spec.remote_name,
                description=remote_spec.description,
                parameters_schema=dict(remote_spec.parameters_schema),
            )
        )
    return tools


def build_remote_client(
    alias: str,
    mcp_url: str,
    *,
    private: bool,
    cached_tools: Sequence[InstalledToolSpaceTool] = (),
) -> RemoteMcpToolClient:
    """Build an MCP client for a bundled Space, sending the HF token only to private Spaces."""
    validated_mcp_url = validate_space_mcp_url(mcp_url)
    token = (config.HF_TOKEN or get_token()) if private else None
    headers = {"Authorization": f"Bearer {token}"} if private and token else {}
    return RemoteMcpToolClient(
        RemoteMcpServerConfig(
            alias=alias,
            url=validated_mcp_url,
            headers=headers,
            request_timeout_s=10.0,
            tool_timeout_s=30.0,
        ),
        known_tools=[
            RemoteToolSpec(
                server_alias=alias,
                remote_name=tool.remote_name,
                namespaced_name=tool.client_tool_name,
                description=tool.description,
                parameters_schema=tool.parameters_schema,
            )
            for tool in cached_tools
            if tool.remote_name
        ],
    )
