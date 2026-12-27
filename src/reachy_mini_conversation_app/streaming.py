"""The audio frames and their conversions, which moved to the companion's `reachy_companion.speech.audio_frames`."""

from reachy_companion.speech.audio_frames import (
    AdditionalOutputs,
    audio_to_float32,
    audio_to_int16,
    frame_rms,
    wait_for_item,
)

__all__ = ["AdditionalOutputs", "audio_to_float32", "audio_to_int16", "frame_rms", "wait_for_item"]
