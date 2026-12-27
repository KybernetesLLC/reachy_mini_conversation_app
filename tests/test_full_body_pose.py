from reachy_mini.utils import create_head_pose

from reachy_mini_conversation_app.movement.full_body_pose import clone_full_body_pose


def test_clone_full_body_pose_is_a_deep_copy() -> None:
    head = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
    original = (head, (1.0, 2.0), 3.0)

    clone = clone_full_body_pose(original)
    head[0, 0] = 999.0

    assert clone[0][0, 0] != 999.0
    assert clone[1] == (1.0, 2.0)
    assert clone[2] == 3.0
