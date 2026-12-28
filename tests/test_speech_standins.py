"""The old paths of the moved speech modules give the very objects the companion defines."""

import reachy_companion.speech.audio_frames as audio_frames
import reachy_companion.speech.audio_startup as audio_startup
import reachy_companion.speech.model_image as model_image_here
import reachy_companion.speech.speech_ports as speech_ports
import reachy_companion.speech.tool as tool_here
import reachy_companion.speech.tool_calls as tool_calls

from reachy_mini_conversation_app import (
    conversation_handler,
    model_image,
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


def test_the_audio_startup_parameters_are_the_companions() -> None:
    """The app's startup config passes its settings and takes the parameters from the companion."""
    assert startup_config.AUDIO_STARTUP_CONFIG is audio_startup.AUDIO_STARTUP_CONFIG
    assert startup_config.WRITE_SETTLE_SECONDS == audio_startup.WRITE_SETTLE_SECONDS
