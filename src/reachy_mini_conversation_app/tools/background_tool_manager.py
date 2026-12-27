"""The background tool manager, which moved to the companion's `reachy_companion.speech.tool_calls`."""

from reachy_companion.speech.tool_calls import (
    ORDER_WAIT_S,
    ORDERED_TOOLS,
    BackgroundTool,
    BackgroundToolManager,
    ToolCallRoutine,
    ToolNotification,
)

__all__ = [
    "ORDERED_TOOLS",
    "ORDER_WAIT_S",
    "BackgroundTool",
    "BackgroundToolManager",
    "ToolCallRoutine",
    "ToolNotification",
]
