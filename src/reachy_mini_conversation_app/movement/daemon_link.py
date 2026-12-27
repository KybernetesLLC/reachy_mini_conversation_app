"""Body: keeps the app connected to the robot daemon.

The app commands his head and antennas over one socket. The daemon answers nothing while its
event loop is held, the socket then closes, and the SDK's client never opens another. This module
opens a new client when the old one goes quiet and hands it to the movement loop, which puts it
in place.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Protocol

from reachy_mini.io.ws_client import WSClient

logger = logging.getLogger(__name__)

CHECK_SECONDS = 2.0  # between checks of a link that is up, and between tries at one that is down
FIRST_POSE_SECONDS = 5.0  # a new client that has no pose by then is dropped and tried again
ADOPT_SECONDS = 5.0  # the movement loop takes a client within a tick, unless it has stopped


class Robot(Protocol):
    """The part of the SDK's robot this module uses: its present client."""

    client: WSClient


class DaemonLink:
    """Replaces the robot's client whenever the daemon stops answering on it."""

    def __init__(self, robot: Robot, adopt: Callable[[WSClient], threading.Event]) -> None:
        """Watch `robot`; nothing runs until `start`.

        Args:
            robot: The robot whose client is watched.
            adopt: Hands a new client to the movement loop. The event it returns is set once the
                client is in place.

        """
        self._robot = robot
        self._adopt = adopt
        self._stopped = threading.Event()

    def start(self) -> None:
        """Watch the link on a thread of its own, until `stop`."""
        threading.Thread(target=self._run, name="daemon-link", daemon=True).start()

    def stop(self) -> None:
        """Stop watching; a client still being opened is closed rather than used."""
        self._stopped.set()

    def _run(self) -> None:
        """Check the link every CHECK_SECONDS, and bring a lost one back."""
        while not self._stopped.wait(CHECK_SECONDS):
            try:
                if not self._robot.client.is_connected():
                    self._bring_back()
            except Exception:  # isolation boundary: one failed check must not end the watch
                logger.exception("daemon link: the check failed; trying again")

    def _bring_back(self) -> None:
        """Try until the daemon answers, on the old client or on a new one."""
        lost_at = time.monotonic()
        old = self._robot.client
        logger.warning("daemon link: lost; reconnecting")
        while not self._stopped.is_set():
            new = self._open()
            if old.is_connected():
                if new is not None:
                    new.disconnect()
                logger.info("daemon link: back by itself after %.0f s", time.monotonic() - lost_at)
                return
            if new is not None:
                self._replace(old, new)
                logger.info(
                    "daemon link: back on a new connection after %.0f s", time.monotonic() - lost_at
                )
                return
            self._stopped.wait(CHECK_SECONDS)

    def _open(self) -> WSClient | None:
        """Return a new client that holds his present pose, or None if the daemon gave none."""
        try:
            client = WSClient(self._robot.client.host, self._robot.client.port)
            client.wait_for_connection(timeout=FIRST_POSE_SECONDS)
        except (OSError, TimeoutError) as error:
            logger.debug("daemon link: no answer yet: %s", error)
            return None
        return client

    def _replace(self, old: WSClient, new: WSClient) -> None:
        """Have the movement loop take `new`, then close `old`."""
        if self._stopped.is_set():
            new.disconnect()
            return
        if not self._adopt(new).wait(ADOPT_SECONDS):
            logger.warning("daemon link: the movement loop has not taken the new connection")
        old.disconnect()
