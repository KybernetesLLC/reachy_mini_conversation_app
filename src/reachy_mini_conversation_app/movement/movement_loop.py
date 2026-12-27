"""Body: the loop that sends his pose to the robot, 60 times a second, on a thread of its own.

`MovementManager` is the only way in. The rule that keeps it safe: every call from another thread
puts one command on one queue, and the loop's own thread alone takes them, all of them, at the
start of a step. So a command runs whole between two poses sent, and no other part of the movement
needs a lock. A part never takes from the queue and never starts a thread.

The parts, each the only writer of its own state:
- `MoveQueue`: what plays now and next.
- `ListeningAntennas`: whether he listens, and the antennas while he does.
- `RobotOutput`: what is sent, and the catch-up after a lost link.

See: docs/formal/posture
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from functools import partial
from queue import Empty, SimpleQueue

import numpy as np
from numpy.typing import NDArray
from reachy_mini import ReachyMini
from reachy_mini.io.ws_client import WSClient
from reachy_mini.motion.move import Move

from reachy_mini_conversation_app.movement.breathing import BreathingFeel
from reachy_mini_conversation_app.movement.listening_antennas import ListeningAntennas
from reachy_mini_conversation_app.movement.move_queue import HoldRequest, MoveQueue
from reachy_mini_conversation_app.movement.queued_moves import HoldPoseMove, SequenceFrame
from reachy_mini_conversation_app.movement.robot_output import (
    CONTROL_LOOP_FREQUENCY_HZ,
    RobotOutput,
)

logger = logging.getLogger(__name__)

STEP_SECONDS = 1.0 / CONTROL_LOOP_FREQUENCY_HZ
STILL_START_EASE_SECONDS = 0.1


class MovementManager:
    """What speech, the tools and the supervisor ask of his body, and the loop that does it.

    Every method but `start` and `stop` returns at once, from any thread; what it asks for happens
    at the loop's next step.

    Args:
        current_robot: The robot.
        clock: A clock that does not go backwards, in seconds.
    """

    def __init__(
        self, current_robot: ReachyMini, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        """Put the parts together; nothing moves until `start`."""
        self._now = clock
        self._commands: SimpleQueue[Callable[[], None]] = SimpleQueue()
        self._output = RobotOutput(current_robot, clock)
        self._moves = MoveQueue(current_robot, clock)
        self._listening = ListeningAntennas(self._output.last_sent[1], clock)
        self._step_began_at = clock()
        # The app's console reads this by name, to leave the head's wobble off once he has stopped.
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, *, hold_still: bool = False) -> None:
        """Start the loop from the robot's present pose.

        Args:
            hold_still: Hold that pose from the first step, so that a folded robot does not lift
                itself to breathe before it is asked to move.
        """
        if self._thread is not None and self._thread.is_alive():
            logger.warning("Move worker already running; start() ignored")
            return
        self._start_from_the_robot()
        if hold_still:
            self._hold_still()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        logger.debug("Move worker started")

    def stop(self) -> None:
        """Stop the loop, and wait for its thread to end."""
        if self._thread is None or not self._thread.is_alive():
            logger.debug("Move worker not running; stop() ignored")
            return
        logger.info("Stopping movement manager...")
        self.clear_move_queue()
        self._stop_event.set()
        self._thread.join()
        self._thread = None
        logger.debug("Move worker stopped")

    def _start_from_the_robot(self) -> None:
        """Give every part the robot's present pose, before the loop's thread exists."""
        pose = self._output.read_start_pose()
        if pose is not None:
            self._moves.start_at(pose)
            self._listening.stand_at(pose[1])

    def _hold_still(self) -> None:
        """Queue a hold of the pose he starts from, ahead of the loop's first step."""
        head, antennas, body_yaw = self._output.last_sent
        self.hold_pose(head, antennas, STILL_START_EASE_SECONDS, body_yaw=body_yaw)
        logger.info("Holding still until the supervisor moves the robot")

    # The loop, on its own thread

    def _run(self) -> None:
        """Take one step every STEP_SECONDS, until `stop`."""
        logger.debug("Starting enhanced movement control loop (100Hz)")
        while not self._stop_event.is_set():
            began_at = self._now()
            self._step(began_at)
            seconds_left = STEP_SECONDS - (self._now() - began_at)
            if seconds_left > 0:
                time.sleep(seconds_left)
        logger.debug("Movement control loop stopped")

    def _step(self, now: float) -> None:
        """Take the commands, decide what plays, and send one pose.

        The order matters: a command counts in the pose of the step that takes it, and exactly one
        pose is sent.
        """
        self._step_began_at = now
        self._take_commands()
        if self._listening.apply_deferred(self._output.last_sent[1]):
            self._moves.note_activity()
        self._moves.advance(
            now, sent=self._output.last_sent, is_listening=self._listening.is_listening
        )
        head, antennas, body_yaw = self._moves.pose_at(now)
        if not isinstance(self._moves.current, HoldPoseMove):
            antennas = self._listening.antennas_to_send(antennas)
        self._output.send((head, antennas, body_yaw))

    def _take_commands(self) -> None:
        """Run every command that waits, in the order they were given.

        Only the loop's thread calls this, and nothing else takes from the queue.
        """
        while True:
            try:
                command = self._commands.get_nowait()
            except Empty:
                return
            command()

    # What other threads may ask for

    def queue_move(self, move: Move) -> None:
        """Queue a move behind those that wait."""
        self._commands.put(partial(self._moves.add, move))

    def queue_watched_move(self, move: Move) -> threading.Event:
        """Queue a move, and return an event that is set once it has played or was dropped."""
        done = threading.Event()
        self._commands.put(partial(self._moves.add_watched, move, done))
        return done

    def play_sequence(self, frames: Sequence[SequenceFrame]) -> None:
        """Queue a sequence of poses, eased into from the last pose sent."""
        self._commands.put(partial(self._play_sequence, frames))

    def _play_sequence(self, frames: Sequence[SequenceFrame]) -> None:
        self._moves.add_sequence(frames, start=self._output.last_sent)

    def clear_move_queue(self) -> None:
        """Drop the current move and those that wait."""
        self._commands.put(self._moves.clear)

    def hold_pose(
        self,
        target_head_pose: NDArray[np.float64],
        target_antennas: tuple[float, float],
        ease_seconds: float,
        *,
        body_yaw: float | None = None,
        only_over_a_hold: bool = False,
    ) -> None:
        """Hold a pose until it is released, in place of any move that plays or waits.

        Args:
            target_head_pose: The head pose, 4x4, in the world frame.
            target_antennas: The antennas, [right, left] radians.
            ease_seconds: How long the ease into it lasts, from the last pose sent.
            body_yaw: The body's yaw in radians; None keeps the last one sent.
            only_over_a_hold: Hold it only if a hold is all that plays, so that a gaze never cuts
                an emotion, a cue or a micro-move.
        """
        request = HoldRequest(
            target_head_pose, target_antennas, ease_seconds, body_yaw, only_over_a_hold
        )
        self._commands.put(partial(self._hold, request))

    def _hold(self, request: HoldRequest) -> None:
        self._moves.hold(request, start=self._output.last_sent)

    def release_hold(self) -> None:
        """Release the held pose, so that he breathes again; with none held, end a dance.

        Only a dance that says `ends_on_release` ends so. Any other move plays on.
        """
        self._commands.put(self._release)

    def _release(self) -> None:
        # The antennas he froze when he began to listen are from before the hold. He stands still
        # where the hold left them instead, or they would jump.
        if self._moves.release() and self._listening.is_listening:
            self._listening.stand_at(self._output.last_sent[1])

    def turn_idle_body(self, yaw: float, seconds: float) -> None:
        """Turn the body and the breathing head to `yaw` radians, now or when he next breathes."""
        self._commands.put(partial(self._turn_idle_body, yaw, seconds))

    def _turn_idle_body(self, yaw: float, seconds: float) -> None:
        self._moves.turn_body(yaw, seconds, self._step_began_at)

    def set_breathing(self, rate_scale: float, depth_scale: float, pitch_offset: float) -> None:
        """Set how he breathes, now and from here on.

        Args:
            rate_scale: The rate, as a multiple of the plain breath's.
            depth_scale: The depth, as a multiple of the plain breath's.
            pitch_offset: The resting head pitch, radians, positive downward.
        """
        feel = (rate_scale, depth_scale, pitch_offset)
        self._commands.put(partial(self._moves.set_breathing, feel))

    @property
    def breathing_feel(self) -> BreathingFeel:
        """How he breathes: the rate scale, the depth scale and the resting pitch in radians."""
        return self._moves.breathing_feel

    def set_listening(self, listening: bool) -> None:
        """Have his antennas stand still while he listens; he does not start to breathe then.

        The last of several quick changes is the one that counts.
        """
        self._commands.put(partial(self._set_listening, listening=listening))

    def _set_listening(self, *, listening: bool) -> None:
        if self._listening.ask(listening=listening, sent=self._output.last_sent[1]):
            self._moves.note_activity()

    def adopt_client(self, client: WSClient) -> threading.Event:
        """Command the robot through a new client, starting from the robot's present pose.

        Returns:
            An event that is set once the client is in place and that pose has been read.
        """
        adopted = threading.Event()
        self._commands.put(partial(self._adopt, client, adopted))
        return adopted

    def _adopt(self, client: WSClient, adopted: threading.Event) -> None:
        self._output.adopt(client)
        adopted.set()
