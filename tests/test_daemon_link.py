"""The app's link to the robot daemon: lost, and brought back without a restart."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from types import SimpleNamespace

import numpy as np
import pytest
from reachy_mini.io.protocol import HeadPoseMsg, JointPositionsMsg
from reachy_mini.io.ws_client import WSClient
from reachy_mini.utils import create_head_pose
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import ServerConnection, serve

from reachy_mini_conversation_app.movement import daemon_link
from reachy_mini_conversation_app.movement.daemon_link import DaemonLink


class FakeDaemon:
    """A socket server that streams a pose as the daemon does, and can close on its clients."""

    def __init__(self) -> None:
        self.body_yaw = 0.0
        self.connections: list[ServerConnection] = []
        self.accepting = True
        self.server = serve(self._stream, "127.0.0.1", 0)
        self.port = self.server.socket.getsockname()[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _stream(self, connection: ServerConnection) -> None:
        if not self.accepting:
            return
        self.connections.append(connection)
        head = create_head_pose(0, 0, 0, 0, 0, 0).tolist()
        try:
            while True:
                joints = [self.body_yaw] + [0.0] * 6
                connection.send(
                    JointPositionsMsg(
                        head_joint_positions=joints, antennas_joint_positions=[0.0, 0.0]
                    ).model_dump_json()
                )
                connection.send(HeadPoseMsg(head_pose=head).model_dump_json())
                time.sleep(0.02)
        except ConnectionClosed:
            return

    def drop_clients(self) -> None:
        for connection in list(self.connections):
            connection.close()


@pytest.fixture
def daemon(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeDaemon]:
    monkeypatch.setattr(daemon_link, "CHECK_SECONDS", 0.05)
    monkeypatch.setattr(daemon_link, "FIRST_POSE_SECONDS", 0.5)
    fake = FakeDaemon()
    yield fake
    fake.server.shutdown()


def _connected(daemon: FakeDaemon) -> WSClient:
    client = WSClient("127.0.0.1", daemon.port)
    client.wait_for_connection()
    return client


def _wait_for(predicate: Callable[[], bool], timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _adopts_at_once(
    robot: SimpleNamespace, seen_yaw: list[float]
) -> Callable[[WSClient], threading.Event]:
    def adopt(client: WSClient) -> threading.Event:
        seen_yaw.append(client.get_current_joints()[0][0])
        robot.client = client
        adopted = threading.Event()
        adopted.set()
        return adopted

    return adopt


def test_a_closed_link_comes_back_holding_the_present_pose(daemon: FakeDaemon) -> None:
    first = _connected(daemon)
    robot, seen_yaw = SimpleNamespace(client=first), []
    link = DaemonLink(robot, _adopts_at_once(robot, seen_yaw))
    link.start()
    daemon.body_yaw = 0.7
    daemon.drop_clients()
    assert _wait_for(lambda: robot.client is not first and first._ws is None)
    link.stop()
    assert seen_yaw == [0.7]
    assert robot.client.is_connected()
    assert first._ws is None  # closed, so the daemon holds one client
    robot.client.disconnect()


def test_a_daemon_that_gives_no_pose_is_tried_until_it_does(daemon: FakeDaemon) -> None:
    first = _connected(daemon)
    robot = SimpleNamespace(client=first)
    link = DaemonLink(robot, _adopts_at_once(robot, []))
    daemon.accepting = False
    daemon.drop_clients()
    link.start()
    assert not _wait_for(lambda: robot.client is not first, timeout=4.0)
    daemon.accepting = True
    assert _wait_for(lambda: robot.client is not first)
    link.stop()
    robot.client.disconnect()


def test_a_link_that_is_up_is_left_alone(daemon: FakeDaemon) -> None:
    first = _connected(daemon)
    robot = SimpleNamespace(client=first)
    link = DaemonLink(robot, _adopts_at_once(robot, []))
    link.start()
    time.sleep(0.5)
    link.stop()
    assert robot.client is first and len(daemon.connections) == 1
    first.disconnect()


class QuietThenBack:
    """A client whose daemon was held for a moment: quiet at the first check, answering after."""

    host, port = "127.0.0.1", 0

    def __init__(self) -> None:
        self.answers = [False]

    def is_connected(self) -> bool:
        return self.answers.pop() if self.answers else True


def test_a_link_that_answers_again_is_kept_and_the_new_one_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old, closed, adopted = QuietThenBack(), [], []
    new = SimpleNamespace(disconnect=lambda: closed.append("new"))
    link = DaemonLink(SimpleNamespace(client=old), adopted.append)  # type: ignore[arg-type]
    monkeypatch.setattr(link, "_open", lambda: new)
    assert not old.is_connected()
    link._bring_back()
    assert closed == ["new"] and adopted == []


def test_the_fake_daemons_pose_is_one_the_sdk_reads(daemon: FakeDaemon) -> None:
    client = _connected(daemon)
    assert np.allclose(client.get_current_head_pose(), create_head_pose(0, 0, 0, 0, 0, 0))
    client.disconnect()
