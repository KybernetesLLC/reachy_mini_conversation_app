"""Helpers for app startup and shutdown lifecycle behavior."""

import logging
from pathlib import Path

from reachy_mini_conversation_app.config import config, set_custom_profile
from reachy_mini_conversation_app.profile_store import DEFAULT_PROFILE_NAME
from reachy_mini_conversation_app.tools.core_tools import initialize_tools



def initialize_tools_with_default_fallback(
    instance_path: str | Path | None,
    logger: logging.Logger,
) -> str | None:
    """Load the tool registry, degrading to the default profile if need be.

    Returns the profile that was abandoned, or None when the selection loaded.
    """
    try:
        initialize_tools(instance_path=instance_path)
        return None
    except Exception as exc:
        selected_profile = config.REACHY_MINI_CUSTOM_PROFILE
        if not selected_profile or selected_profile == DEFAULT_PROFILE_NAME:
            raise

        # set_custom_profile is a no-op while LOCKED_PROFILE is pinned, so
        # confirm the switch took effect before announcing a fallback.
        set_custom_profile(DEFAULT_PROFILE_NAME)
        if config.REACHY_MINI_CUSTOM_PROFILE != DEFAULT_PROFILE_NAME:
            logger.error(
                "Profile %r could not be loaded (%s) and this build is locked to it, "
                "so there is no profile to fall back to.",
                selected_profile,
                exc,
            )
            raise

        logger.error(
            "Profile %r could not be loaded (%s); starting on the %r profile instead. "
            "Repair or reselect it to restore it.",
            selected_profile,
            exc,
            DEFAULT_PROFILE_NAME,
        )
        initialize_tools(instance_path=instance_path, force=True)
        return selected_profile
