"""The old paths of the moved speech modules give the very objects the companion defines."""

import reachy_companion.speech.audio_frames as audio_frames
import reachy_companion.speech.audio_startup as audio_startup
import reachy_companion.speech.capture_watch as capture_watch
import reachy_companion.speech.model_image as model_image_here
import reachy_companion.speech.reply_playback as reply_playback
import reachy_companion.speech.sound_files as sound_files
import reachy_companion.speech.speaker_monitor as speaker_monitor
import reachy_companion.speech.speaker_rebuild as speaker_rebuild
import reachy_companion.speech.speech_ports as speech_ports
import reachy_companion.speech.tool as tool_here
import reachy_companion.speech.tool_calls as tool_calls

from reachy_mini_conversation_app import (
    conversation_handler,
    model_image,
    playback_health,
    streaming,
)
from reachy_mini_conversation_app.audio import startup_config
from reachy_mini_conversation_app.tools import background_tool_manager, core_tools, tool_constants


def test_the_tool_base_is_one_class_whichever_path_imports_it() -> None:
    """A tool file written against the old path subclasses the companion's Tool."""
    assert core_tools.Tool is tool_here.Tool
    assert core_tools.ToolDependencies is tool_here.ToolDependencies
    assert core_tools.ToolSpec is tool_here.ToolSpec


def test_the_call_manager_and_its_states_are_the_companions() -> None:
    """The handler reads its reports through the old path and the companion builds them."""
    assert background_tool_manager.BackgroundToolManager is tool_calls.BackgroundToolManager
    assert background_tool_manager.ToolCallRoutine is tool_calls.ToolCallRoutine
    assert background_tool_manager.ToolNotification is tool_calls.ToolNotification
    assert background_tool_manager.ORDERED_TOOLS is tool_calls.ORDERED_TOOLS
    assert tool_constants.ToolState is tool_calls.ToolState


def test_the_frames_the_handler_and_the_picture_encoder_are_the_companions() -> None:
    """The console tests isinstance against AdditionalOutputs: a second class would fail them."""
    assert streaming.AdditionalOutputs is audio_frames.AdditionalOutputs
    assert streaming.frame_rms is audio_frames.frame_rms
    assert conversation_handler.ConversationHandler is speech_ports.ConversationHandler
    assert model_image.MODEL_IMAGE is model_image_here.MODEL_IMAGE


def test_the_checks_on_his_sound_are_the_companions() -> None:
    """The console reads each check through the old path and the companion defines it."""
    assert playback_health.GOVERNOR is speaker_rebuild.GOVERNOR
    assert playback_health.MEDIA_LOCK is speaker_rebuild.MEDIA_LOCK
    assert playback_health.under_media_lock is speaker_rebuild.under_media_lock
    assert playback_health.idle_policies is speaker_rebuild.idle_policies
    assert playback_health.CaptureWatch is capture_watch.CaptureWatch
    assert playback_health.act_on_capture is capture_watch.act_on_capture
    assert playback_health.ReplyTracker is reply_playback.ReplyTracker
    assert playback_health.check_playback is reply_playback.check_playback
    assert playback_health.SpeakerMonitor is speaker_monitor.SpeakerMonitor
    assert playback_health.keep_monitor is speaker_monitor.keep_monitor
    assert playback_health.SOUNDS is sound_files.SOUNDS
    assert playback_health.install_sound_wrap is sound_files.install_sound_wrap
    assert playback_health.stop_sound is sound_files.stop_sound


def test_the_audio_startup_parameters_are_the_companions() -> None:
    """The app's startup config passes its settings and takes the parameters from the companion."""
    assert startup_config.AUDIO_STARTUP_CONFIG is audio_startup.AUDIO_STARTUP_CONFIG
    assert startup_config.WRITE_SETTLE_SECONDS == audio_startup.WRITE_SETTLE_SECONDS
