"""The Pollen Space that the companion's web search falls back to (its ``thinking.pollen_search``)."""

from reachy_mini_conversation_app.mcp_client import RemoteToolSpec, build_namespaced_tool_name


# By Space, so a call needs no discovery.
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
}
