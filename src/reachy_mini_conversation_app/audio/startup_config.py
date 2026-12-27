"""Startup configuration for the Reachy Mini audio processor, which is the companion's.

The tuned parameters and the profile's `audio.toml` overrides are
`reachy_companion.speech.audio_startup`. Here the app's settings choose the profile.
"""

from __future__ import annotations

import logging
from pathlib import Path

from reachy_companion.speech import audio_startup
from reachy_companion.speech.audio_startup import (
    AUDIO_OVERRIDES_FILE,
    AUDIO_STARTUP_CONFIG,
    WRITE_SETTLE_SECONDS,
)

from reachy_mini_conversation_app.config import config

__all__ = [
    "AUDIO_OVERRIDES_FILE",
    "AUDIO_STARTUP_CONFIG",
    "WRITE_SETTLE_SECONDS",
    "apply_audio_startup_config",
]


def apply_audio_startup_config(
    robot: object,
    *,
    logger: logging.Logger | None = None,
    verify: bool = True,
    write_settle_seconds: float = WRITE_SETTLE_SECONDS,
    overrides_path: Path | None = None,
) -> bool:
    """Apply the tuned XVF3800 audio configuration, with the app's selected profile's overrides."""
    return audio_startup.apply_audio_startup_config(
        robot,
        config,
        logger=logger,
        verify=verify,
        write_settle_seconds=write_settle_seconds,
        overrides_path=overrides_path,
    )
