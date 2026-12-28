"""What the tests of the speech handler and the console share: the ports the app fills in."""

from reachy_companion.speech.speech_ports import SpeechPorts

from reachy_mini_conversation_app.tools import camera as camera_tool
from reachy_mini_conversation_app.tools import core_tools


def speech_ports() -> SpeechPorts:
    """Return the ports as main.py fills them: the camera tool module and the app's registry."""
    return SpeechPorts(camera=camera_tool, tools=lambda: core_tools.get_registry())
