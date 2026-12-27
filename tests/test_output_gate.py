"""The fork's tools do not run when their name leaks into a reply, unless they opt in.

The check on what he is about to say is the companion's (reachy_companion.speech.spoken_check),
and its tests are there.
"""

from __future__ import annotations

from reachy_mini_conversation_app.tools import core_tools


def test_tools_opt_in_to_running_when_leaked() -> None:
    assert core_tools.Tool.leak_safe is False
