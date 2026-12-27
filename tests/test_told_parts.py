"""What a session takes from the parts he is told."""

from __future__ import annotations

from reachy_mini_conversation_app.told_parts import part_memories, part_messages, take
from reachy_mini_conversation_app.told_text import compose_tail
from told_support import HI, MEMORY, SESSION, part, view_with


def test_the_memories_part_is_taken_only_for_its_own_session() -> None:
    """A memories part looked up for another session, or with no session, is never shown."""
    assert part_memories(part("memories", 3, [MEMORY], session=SESSION), SESSION) == (MEMORY,)
    assert part_memories(part("memories", 3, [MEMORY], session=SESSION - 1), SESSION) == ()
    assert part_memories(part("memories", 3, [MEMORY], session=None), SESSION) == ()
    assert part_memories(part("memories", 3, None, session=SESSION), SESSION) == ()


def test_a_take_holds_the_sessions_memories_and_writes_no_front() -> None:
    """The memories part reaches the view's tail, and taking it is no reason to write the front."""
    view, reasons = take(view_with(), {"memories": part("memories", 4, [MEMORY])}, 1.0)
    assert view.memories == (MEMORY,) and reasons == []
    assert MEMORY in compose_tail(view)


def test_only_lines_of_text_are_taken_from_the_messages_part() -> None:
    """The messages part yields only non-blank strings from a list."""
    assert part_messages(part("messages", 2, [HI, "", "   ", 3, None, ["x"]])) == (HI,)
    assert part_messages(part("messages", 2, {"lines": [HI]})) == ()
    assert part_messages(None) == ()
