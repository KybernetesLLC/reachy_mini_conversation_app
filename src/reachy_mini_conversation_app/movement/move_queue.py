"""Body: what he plays now and what comes next.

Moves play one after another, each to its end. Three things do not simply wait their turn:
- A hold never ends, so a move queued behind one sets it aside, and it is held again afterwards.
- Breathing starts by itself once nothing has played for a moment and he does not listen, and any
  queued move ends it.
- A hold asked for replaces whatever plays or waits.

This part owns the queue, the move that plays, the hold set aside, a turn that waits for the next
breathing, and the last pose played. The movement loop calls it on its own thread, and takes the
commands of other threads there: nothing here is safe to call from elsewhere.

See: docs/formal/posture
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from reachy_companion.base.numeric import finite_number
from reachy_mini.motion.move import Move

from reachy_mini_conversation_app.movement.breathing import PLAIN_FEEL, BreathingFeel, BreathingMove
from reachy_mini_conversation_app.movement.full_body_pose import FullBodyPose, level_head, turned
from reachy_mini_conversation_app.movement.queued_moves import (
    HoldPoseMove,
    PoseSequenceMove,
    SequenceFrame,
)

logger = logging.getLogger(__name__)

IDLE_SECONDS_BEFORE_BREATHING = 0.3
HOLD_RETURN_SECONDS = 0.8  # the ease back to a hold that a move set aside
REST_ANTENNAS = (-0.1745, 0.1745)  # for a move that names none: 10 degrees out


class RobotReadings(Protocol):
    """What breathing reads of the robot as it starts. Neither call waits for the robot."""

    def get_current_joint_positions(self) -> tuple[Sequence[float], Sequence[float]]:
        """Return the head's joints, the body's yaw first, and the antennas, in radians."""
        ...

    def get_current_head_pose(self) -> NDArray[np.float64]:
        """Return the head pose, 4x4, in the world frame."""
        ...


@dataclass(frozen=True)
class HoldRequest:
    """A pose to hold until it is released.

    Attributes:
        head: The head pose, 4x4, in the world frame.
        antennas: The antennas, [right, left] radians.
        ease_seconds: How long the ease into it lasts.
        body_yaw: The body's yaw in radians; None keeps the last one sent.
        only_over_a_hold: Hold it only if a hold is all that plays.
    """

    head: NDArray[np.float64]
    antennas: tuple[float, float]
    ease_seconds: float
    body_yaw: float | None = None
    only_over_a_hold: bool = False


class MoveQueue:
    """The moves he plays, one after another, and the breathing between them.

    Args:
        robot: The robot, read when breathing starts.
        clock: A clock that does not go backwards, in seconds.

    Attributes:
        current: The move that plays, or None between moves.
        breathing_feel: How his mood has him breathe, now and in every later breathing. It is
            replaced whole, so another thread may read it.
    """

    def __init__(self, robot: RobotReadings, clock: Callable[[], float]) -> None:
        """Begin with nothing to play, at a level pose."""
        self.current: Move | None = None
        self.breathing_feel: BreathingFeel = PLAIN_FEEL
        self._robot = robot
        self._now = clock
        self._queued: deque[Move] = deque()
        self._started_at = 0.0  # when the current move started
        self._active_at = clock()  # when he was last asked for something
        self._last_pose: FullBodyPose = (level_head(), (0.0, 0.0), 0.0)
        # What the current move is turned by: the body's yaw as it started, or None.
        self._turned_by: float | None = None
        self._held_aside: FullBodyPose | None = None
        self._pending_turn: tuple[float, float] | None = None  # (yaw, seconds)
        # Moves a tool waits for, each with the event to set once it is over.
        self._watched: list[tuple[Move, threading.Event]] = []

    # Each step of the loop

    def advance(self, now: float, *, sent: FullBodyPose, is_listening: bool) -> None:
        """Decide what plays at this step.

        Args:
            now: When this step began.
            sent: The last pose sent, from which a hold set aside is eased back to.
            is_listening: Whether he listens; he does not start to breathe while he does.
        """
        self._set_hold_aside()
        self._start_next(now, sent)
        self._tell_watched_that_are_over()
        self._breathe_when_idle(now, is_listening=is_listening)

    def pose_at(self, now: float) -> FullBodyPose:
        """Return the pose the current move has reached, or the last one played between moves."""
        if self.current is None:
            return self._last_pose
        head, antennas, yaw = self.current.evaluate(now - self._started_at)
        if self._turned_by is not None:
            if head is not None:
                head = turned(np.asarray(head, dtype=np.float64), self._turned_by)
            yaw = self._turned_by + (0.0 if yaw is None else float(yaw))
        if head is None:
            head = level_head()
        if antennas is None:
            antennas = REST_ANTENNAS
        if yaw is None:
            yaw = self._last_pose[2]  # a move that leaves the body alone does not turn it
        self._last_pose = (
            head.copy(),
            (float(antennas[0]), float(antennas[1])),
            float(yaw),
        )
        return self._last_pose

    def is_holding(self) -> bool:
        """Return whether a hold plays, waits or is set aside."""
        return (
            self._held_aside is not None
            or isinstance(self.current, HoldPoseMove)
            or any(isinstance(move, HoldPoseMove) for move in self._queued)
        )

    def _set_hold_aside(self) -> None:
        """Set the current hold aside when another kind of move waits behind it."""
        hold = self.current
        if not isinstance(hold, HoldPoseMove) or not self._queued:
            return
        if isinstance(self._queued[0], HoldPoseMove):
            return
        self._held_aside = hold.target
        self.current = None
        logger.info("A move sets the held pose aside; it is held again afterwards")

    def _start_next(self, now: float, sent: FullBodyPose) -> None:
        """Start the next move once the current one has ended; the hold set aside comes last."""
        if self.current is not None and now - self._started_at < self.current.duration:
            return
        self.current = None
        if not self._queued and self._held_aside is not None:
            self._queued.append(HoldPoseMove(self._held_aside, sent, HOLD_RETURN_SECONDS))
            self._held_aside = None
        if self._queued:
            self._start(self._queued.popleft(), now)

    def _start(self, move: Move, now: float) -> None:
        """Make `move` the current one."""
        self.current = move
        self._started_at = now
        self._turned_by = self._last_pose[2] if _is_relative_to_body(move) else None
        if isinstance(move, BreathingMove):
            move.take_feel(self.breathing_feel)
            if self._pending_turn is not None:
                move.turn_body(*self._pending_turn, 0.0)
                self._pending_turn = None
        logger.debug("Starting new move, duration: %ss", move.duration)

    def _tell_watched_that_are_over(self) -> None:
        """Set the event of every watched move that neither plays nor waits: played or dropped."""
        still_watched = []
        for move, done in self._watched:
            if self.current is move or any(queued is move for queued in self._queued):
                still_watched.append((move, done))
            else:
                done.set()
        self._watched = still_watched

    def _breathe_when_idle(self, now: float, *, is_listening: bool) -> None:
        """Queue breathing once nothing has played for a moment; end it when a move waits."""
        if isinstance(self.current, BreathingMove) and self._queued:
            self.current = None
            logger.debug("Stopping breathing due to new move activity")
            return
        if self.current is not None or self._queued or is_listening:
            return
        idle_seconds = now - self._active_at
        if idle_seconds < IDLE_SECONDS_BEFORE_BREATHING:
            return
        try:
            breathing = self._breathing_from_here()
        except Exception as error:  # isolation boundary: a bad read must not end the movement loop
            logger.debug("the traceback of breathing's start", exc_info=True)
            _tell_breathing_failed(error)
            return
        self.note_activity()
        self._queued.append(breathing)
        logger.debug("Started breathing after %.1fs of inactivity", idle_seconds)

    def _breathing_from_here(self) -> BreathingMove:
        """Return a breathing that starts from where the robot is."""
        head_joints, antennas = self._robot.get_current_joint_positions()
        head = self._robot.get_current_head_pose()
        return BreathingMove(head, antennas, body_yaw=float(head_joints[0]))

    # What he is asked for

    def start_at(self, pose: FullBodyPose) -> None:
        """Take `pose` as the last one played, before the first move."""
        self._last_pose = pose

    def add(self, move: object) -> None:
        """Queue a move behind those that wait; anything else is refused with a warning."""
        if not isinstance(move, Move):
            logger.warning("Ignored queue_move command with invalid payload: %s", move)
            return
        self._queued.append(move)
        self.note_activity()
        logger.debug(
            "Queued move with duration %.2fs, queue size: %s", move.duration, len(self._queued)
        )

    def add_watched(self, move: Move, done: threading.Event) -> None:
        """Queue a move, and set `done` once it has played or was dropped."""
        self._watched.append((move, done))
        self.add(move)

    def add_sequence(self, frames: Sequence[SequenceFrame], start: FullBodyPose) -> None:
        """Queue a sequence of poses that is eased into from `start`."""
        sequence = PoseSequenceMove(frames, start)
        self._queued.append(sequence)
        self.note_activity()
        logger.info(
            "Playing a pose sequence of %d frames over %.2fs",
            len(sequence.frames),
            sequence.duration,
        )

    def clear(self) -> None:
        """Drop the current move and those that wait; a hold set aside is held again."""
        self._drop_moves()
        logger.info("Cleared move queue and stopped current move")

    def hold(self, request: HoldRequest, start: FullBodyPose) -> None:
        """Hold a pose, eased into from `start`, in place of all that plays, waits or is held."""
        if request.only_over_a_hold and not self._only_a_hold_plays():
            logger.debug("A gaze hold was skipped: a move is playing")
            return
        yaw = start[2] if request.body_yaw is None else float(request.body_yaw)
        self._pending_turn = None  # the hold's own body yaw wins
        self._held_aside = None
        self._drop_moves()
        self._queued.append(
            HoldPoseMove((request.head, request.antennas, yaw), start, request.ease_seconds)
        )
        self.note_activity()
        logger.info("Holding pose, interpolating over %.2fs", request.ease_seconds)

    def release(self) -> bool:
        """Release a hold with all that plays or waits over it, or else end a dance that says so.

        With nothing held, only the moves marked `ends_on_release` are dropped.

        Returns:
            Whether a hold was released.
        """
        if self.is_holding():
            self._held_aside = None
            self._drop_moves()
            self.note_activity()
            logger.info("Released held pose")
            return True
        if self._drop_moves_that_end_on_release():
            self.note_activity()
            logger.info("Released: the dance's moves were dropped")
        return False

    def turn_body(self, yaw: float, seconds: float, now: float) -> None:
        """Turn the breathing body to `yaw` radians, now or as soon as he next breathes."""
        try:
            target, turn_seconds = float(yaw), float(seconds)
        except (TypeError, ValueError):
            logger.warning(
                "Ignored turn_idle_body command with invalid payload: %s", (yaw, seconds)
            )
            return
        if isinstance(self.current, BreathingMove):
            self.current.turn_body(target, turn_seconds, now - self._started_at)
            self._pending_turn = None
        else:
            self._pending_turn = (target, turn_seconds)
        logger.info("Turning the idle body to %.2f rad over %.1fs", target, turn_seconds)

    def set_breathing(self, feel: BreathingFeel) -> None:
        """Breathe as `feel` says, now and from here on; refused when a value is not finite."""
        rate, depth, pitch = (finite_number(value) for value in feel)
        if rate is None or depth is None or pitch is None:
            logger.warning("Ignored set_breathing command with invalid payload: %s", feel)
            return
        self.breathing_feel = (rate, depth, pitch)
        if isinstance(self.current, BreathingMove):
            self.current.take_feel(self.breathing_feel)

    def note_activity(self) -> None:
        """Start the wait for breathing again: he was asked for something, or began to listen."""
        self._active_at = self._now()

    def _drop_moves(self) -> None:
        """Drop the current move and those that wait."""
        self._queued.clear()
        self.current = None

    def _drop_moves_that_end_on_release(self) -> bool:
        """Drop the current and waiting moves that a release ends; return whether any was."""
        kept = deque(move for move in self._queued if not _ends_on_release(move))
        is_dropped = len(kept) != len(self._queued)
        self._queued = kept
        if self.current is not None and _ends_on_release(self.current):
            self.current = None
            is_dropped = True
        return is_dropped

    def _only_a_hold_plays(self) -> bool:
        """Return whether a hold plays with nothing waiting behind it and none set aside."""
        return (
            isinstance(self.current, HoldPoseMove) and not self._queued and self._held_aside is None
        )


# The two marks below are read with a default because the tools and the SDK's own moves, which do
# not know of them, are queued too.


def _is_relative_to_body(move: Move) -> bool:
    """Return whether a move is choreographed about a body facing front, so it turns with his."""
    return bool(getattr(move, "relative_to_body", False))


def _ends_on_release(move: Move) -> bool:
    """Return whether a release with nothing held ends this move."""
    return bool(getattr(move, "ends_on_release", False))


def _tell_breathing_failed(error: Exception) -> None:
    """Log a failure without its traceback, since it can repeat at every step of the loop."""
    logger.error("Failed to start breathing: %s", error)
