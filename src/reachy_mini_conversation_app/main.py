"""Entrypoint for the Reachy Mini conversation app."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from reachy_companion.speech.speech_ports import SpeechPorts
from reachy_mini import ReachyMini, ReachyMiniApp

from reachy_mini_conversation_app import app_lifecycle, startup
from reachy_mini_conversation_app.tools import camera as camera_tool
from reachy_mini_conversation_app.tools import core_tools
from reachy_mini_conversation_app.utils import (
    log_connection_troubleshooting,
    parse_args,
    setup_logger,
)

_import_warmup_thread: threading.Thread | None = None


def start_import_warmup() -> threading.Thread:
    """Preload heavy modules in the background while the robot connects.

    The openai realtime tree (~1.5s on the robot) is needed by the realtime
    handler, but not before the robot / media pipelines are up. Importing it
    on a side thread overlaps that cost with robot initialization instead of
    paying it serially. Idempotent; errors are deferred to the real import
    site, which reports them with full context.
    """
    global _import_warmup_thread
    if _import_warmup_thread is None:

        def _preload() -> None:
            try:
                # AsyncOpenAI.realtime is a cached_property whose module tree
                # (~1.6s on the CM4) otherwise loads lazily INSIDE the ws
                # connect phase; same for the websockets client the SDK pulls
                # in __aenter__. Importing plain openai does NOT cover these.
                import openai.resources.realtime  # noqa: F401
                import websockets.asyncio.client  # noqa: F401

                import reachy_mini_conversation_app.huggingface_realtime  # noqa: F401
            except Exception:
                logging.getLogger(__name__).debug("Import warmup failed", exc_info=True)

        _import_warmup_thread = threading.Thread(target=_preload, name="import-warmup", daemon=True)
        _import_warmup_thread.start()
    return _import_warmup_thread


def main() -> None:
    """Entrypoint for the Reachy Mini conversation app."""
    args, _ = parse_args()
    run(args)


def run(
    args: argparse.Namespace,
    robot: ReachyMini = None,
    app_stop_event: threading.Event | None = None,
    settings_app: FastAPI | None = None,
    instance_path: str | None = None,
) -> None:
    """Run the Reachy Mini conversation app."""
    start_import_warmup()
    # Putting these dependencies here makes the dashboard faster to load when the conversation app is installed
    from reachy_mini_conversation_app.config import (
        HF_LOCAL_CONNECTION_MODE,
        get_hf_connection_selection,
        refresh_runtime_config_from_env,
    )
    from reachy_mini_conversation_app.daemon_link import DaemonLink
    from reachy_mini_conversation_app.moves import MovementManager

    logger = setup_logger(args.debug)
    logger.info("Starting Reachy Mini Conversation App")

    if instance_path is not None:
        try:
            from dotenv import load_dotenv

            env_path = Path(instance_path) / ".env"
            if env_path.exists():
                load_dotenv(dotenv_path=str(env_path), override=True)
                refresh_runtime_config_from_env()
                logger.info("Loaded instance configuration from %s", env_path)
        except Exception as e:
            logger.warning("Failed to load instance configuration: %s", e)

    logger.info(
        "Configured Hugging Face realtime backend, connection mode: %s",
        get_hf_connection_selection().mode,
    )

    from reachy_mini_conversation_app.console import LocalStream
    from reachy_mini_conversation_app.tools.core_tools import ToolDependencies

    if robot is None:
        try:
            robot_kwargs = {}
            if args.robot_name is not None:
                robot_kwargs["robot_name"] = args.robot_name

            logger.info("Initializing ReachyMini (SDK will auto-detect appropriate backend)")
            robot = ReachyMini(**robot_kwargs)

        except TimeoutError as e:
            logger.error(
                f"Connection timeout: Failed to connect to Reachy Mini daemon. Details: {e}"
            )
            log_connection_troubleshooting(logger, args.robot_name)
            sys.exit(1)

        except ConnectionError as e:
            logger.error(
                f"Connection failed: Unable to establish connection to Reachy Mini. Details: {e}"
            )
            log_connection_troubleshooting(logger, args.robot_name)
            sys.exit(1)

        except Exception as e:
            logger.error(f"Unexpected error during robot initialization: {type(e).__name__}: {e}")
            logger.error("Please check your configuration and try again.")
            sys.exit(1)

    # The companion (11-02): the supervisor owns the body's yaw, so the daemon must not
    # turn the body to absorb head yaw. ReachyMini() turns it on by default and the
    # daemon keeps the last value, so it goes off here, before any move.
    robot.set_automatic_body_yaw(False)
    logger.info("automatic body yaw: off")

    # The companion (R-36): an app the supervisor starts on its own moves nothing
    # until the supervisor says so -- no wake-up from the fold, no breathing.
    still = not startup.motion_on_start()

    movement_manager = MovementManager(current_robot=robot)

    deps = ToolDependencies(
        reachy_mini=robot,
        movement_manager=movement_manager,
        instance_path=instance_path,
        camera_enabled=not args.no_camera,
    )

    from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler

    hf_connection_selection = get_hf_connection_selection()
    transport_label = (
        "Hugging Face direct websocket"
        if hf_connection_selection.mode == HF_LOCAL_CONNECTION_MODE
        and hf_connection_selection.has_target
        else "Hugging Face session proxy"
    )
    logger.info("Using Hugging Face realtime handler (%s)", transport_label)
    ports = SpeechPorts(camera=camera_tool, tools=core_tools.get_registry)
    handler = HuggingFaceRealtimeHandler(deps, ports)

    stream_manager = LocalStream(
        handler,
        robot,
        settings_app=settings_app,
        instance_path=instance_path,
    )

    # The /rpc surface must be live before the slow startup work below.
    if settings_app is not None:
        stream_manager._init_settings_ui_if_needed()

    try:
        app_lifecycle.initialize_tools_with_default_fallback(instance_path, logger)
    except Exception as e:
        logger.error("Failed to initialize tools: %s", e)
        sys.exit(1)

    # Each async service → its own thread/loop
    movement_manager.start(hold_still=still)
    daemon_link = DaemonLink(robot, movement_manager.adopt_client)
    daemon_link.start()
    # Audio-reactive head motion is driven by the daemon's wobbler, which
    # taps the media pipeline at push_audio_sample. The console stream pushes
    # assistant audio through that pipeline directly.
    robot.enable_wobbling()

    def poll_stop_event() -> None:
        """Poll the stop event to allow graceful shutdown.

        Deliberately does NOT put the robot to sleep: an external stop
        (mobile app, dashboard, app switch) means "stop this app", not
        "power the robot down" — the daemon returns it to the neutral
        pose afterwards, awake and ready for the next app.
        """
        if app_stop_event is not None:
            app_stop_event.wait()

        logger.info("App stop event detected, shutting down...")
        try:
            stream_manager.close()
        except Exception as e:
            logger.error(f"Error while closing stream manager: {e}")

    if app_stop_event:
        threading.Thread(target=poll_stop_event, daemon=True).start()

    try:
        stream_manager.launch()
    except KeyboardInterrupt:
        logger.info("Keyboard interruption in main thread... closing server.")
    finally:
        daemon_link.stop()
        # Stop the motion writes without changing the robot's posture: it stays
        # awake and the daemon returns it to neutral once the process exits.
        movement_manager.stop()
        try:
            robot.disable_wobbling()
        except Exception as e:
            logger.debug(f"Error disabling wobbling during shutdown: {e}")

        # Ensure media is explicitly closed before disconnecting
        try:
            robot.media.close()
        except Exception as e:
            logger.debug(f"Error closing media during shutdown: {e}")

        # prevent connection to keep alive some threads
        robot.client.disconnect()
        time.sleep(1)
        logger.info("Shutdown complete.")


class ReachyMiniConversationApp(ReachyMiniApp):  # type: ignore[misc]
    """Reachy Mini Apps entry point for the conversation app."""

    custom_app_url = "http://0.0.0.0:7860/"
    dont_start_webserver = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Start preloading heavy imports before the robot/media init in wrapped_run."""
        start_import_warmup()
        super().__init__(*args, **kwargs)

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        """Run the Reachy Mini conversation app."""
        asyncio.set_event_loop(asyncio.new_event_loop())

        args, _ = parse_args()

        instance_path = self._get_instance_path().parent
        run(
            args,
            robot=reachy_mini,
            app_stop_event=stop_event,
            settings_app=self.settings_app,
            instance_path=instance_path,
        )


if __name__ == "__main__":
    app = ReachyMiniConversationApp()
    try:
        app.wrapped_run()
    except KeyboardInterrupt:
        app.stop()
