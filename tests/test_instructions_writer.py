"""When the writer sends the front, and when it replaces the tail.

The tests named for a counterexample (`t_nostale` and the others) follow docs/formal/conversation-d.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from reachy_mini_conversation_app.instructions_writer import (
    DROP_WAIT_SECONDS,
    NOT_FOUND_DEADLINE_SECONDS,
    InstructionsWriter,
    is_tail_item,
)
from reachy_mini_conversation_app.told_text import NOW_HEADING, compose_front
from told_support import ACT, HI, NOTE, S1, S2, SESSION, block_part, line_part, now_part, part

WRITER_LOGGER = InstructionsWriter.__module__


class Clock:
    """A monotonic clock the test moves by hand."""

    def __init__(self) -> None:
        """Start at 100 s."""
        self.now = 100.0

    def __call__(self) -> float:
        """Return the current time."""
        return self.now


class Backend:
    """The backend's chat as the writer sees it: item ops applied at once, or deferred.

    While `deferring`, item ops wait (a response runs); `flush` applies them in order. A delete
    of an item not in the chat is answered "not found" with the delete's event id.
    """

    def __init__(self) -> None:
        """Start with an empty chat and a connection-shaped surface that records each call."""
        self.wire: list[tuple[str, object]] = []
        self.chat: list[str] = []
        self.texts: dict[str, str] = {}
        self.deferred: list[tuple[str, dict]] = []
        self.deferring = False
        self.writer: InstructionsWriter | None = None
        self.created = asyncio.Event()

        async def update(session: dict) -> None:
            self.wire.append(("update", session.get("instructions")))

        async def create(item: dict) -> None:
            self.wire.append(("create", item["id"]))
            self._op("create", {"item": item})
            self.created.set()

        async def delete(item_id: str, event_id: str | None = None) -> None:
            self.wire.append(("delete", item_id))
            self._op("delete", {"item_id": item_id, "event_id": event_id})

        self.session = SimpleNamespace(update=update)
        self.conversation = SimpleNamespace(item=SimpleNamespace(create=create, delete=delete))

    def _op(self, kind: str, op: dict) -> None:
        if self.deferring:
            self.deferred.append((kind, op))
        else:
            self._apply(kind, op)

    def _apply(self, kind: str, op: dict) -> None:
        assert self.writer is not None
        if kind == "create":
            item = op["item"]
            self.chat.append(item["id"])
            self.texts[item["id"]] = item["content"][0]["text"]
            self.writer.tail_created(item["id"])
        elif op["item_id"] in self.chat:
            self.chat.remove(op["item_id"])
            self.writer.tail_deleted(op["item_id"])
        else:
            self.writer.tail_not_found(op["event_id"])

    def flush(self) -> None:
        """Apply the deferred ops in order, as a response's end does."""
        deferred, self.deferred = self.deferred, []
        for kind, op in deferred:
            self._apply(kind, op)

    def tails(self) -> list[str]:
        """Return the tail ids now in the chat."""
        return [item_id for item_id in self.chat if is_tail_item(item_id)]

    def tail_ops(self) -> list[str]:
        """Return the kinds of the tail ops sent, in order."""
        return [kind for kind, item_id in self.wire if kind != "update" and is_tail_item(item_id)]

    def updates(self) -> list[str]:
        """Return each front written by session.update, in order."""
        return [text for kind, text in self.wire if kind == "update"]


class Prune:
    """The talk prune's delete call, recorded on the backend's wire."""

    def __init__(self, backend: Backend) -> None:
        """Record calls on `backend`'s wire."""
        self.calls: list[tuple] = []
        self.backend = backend

    async def delete_before(self, conn, item_id, *, through=False, up_to=None) -> int:
        """Record the cut and report one item deleted."""
        self.calls.append((item_id, through, up_to))
        conn.wire.append(("delete_before", item_id))
        return 1


def _writer() -> tuple[InstructionsWriter, Backend, Prune, list[str], Clock]:
    backend = Backend()
    prune = Prune(backend)
    measured: list[str] = []
    clock = Clock()
    writer = InstructionsWriter(
        prune, connection=lambda: backend, clock=clock, on_sent=lambda: measured.append("reset")
    )
    backend.writer = writer
    return writer, backend, prune, measured, clock


async def _open(
    writer: InstructionsWriter, backend: Backend, header: dict | None = None, held=None
) -> None:
    text = writer.connect(
        SESSION, "BASE", "## Your memory\nold turns", header or {"top": 1}, held or {}
    )
    await writer.open(backend, {"type": "realtime", "instructions": text})
    backend.wire.clear()


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_s_joins_the_front_at_once_before_its_deletes() -> None:
    """S joining writes the front at once, then deletes what S covers; each restarts the measure."""
    writer, backend, prune, measured, _ = _writer()
    await _open(backend=backend, writer=writer)
    writer.parts_changed({"summary": part("summary", 2, S1, session=None)})
    await _settle()
    assert backend.wire[0][0] == "update" and "Alli asked about ferries." in backend.wire[0][1]
    assert backend.wire[1] == ("delete_before", "u2")
    assert prune.calls == [("u2", False, 1000.0)]
    assert measured == ["reset", "reset"]  # the write, then its deletes


@pytest.mark.asyncio
async def test_two_front_writes_started_together_never_interleave() -> None:
    """Two sends started together write the front once: the second finds it already sent."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    writer.view = replace(writer.view, base="NEW")
    await asyncio.gather(writer.send("one"), writer.send("two"))
    assert backend.updates() == [compose_front(writer.view)]


@pytest.mark.asyncio
async def test_an_older_or_another_sessions_block_is_never_taken_and_a_clear_of_s_goes_at_once():
    """An older block or another session's is ignored; S's clear writes the front."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    writer.parts_changed({"block": block_part(5, "## Your memory\nfive")})
    writer.parts_changed({"block": block_part(4, "## Your memory\nfour")})
    writer.parts_changed({"block": part("block", 9, {"text": "other session"}, session=4.0)})
    assert writer.view.block.text == "## Your memory\nfive"
    writer.parts_changed({"summary": part("summary", 6, S1, session=None)})
    await _settle()
    writer.parts_changed(
        {"summary": part("summary", 7, {"version": 15.0, "text": None}, session=None)}
    )
    await _settle()
    assert "Alli asked" not in backend.updates()[-1]


@pytest.mark.asyncio
async def test_the_s_a_block_names_joins_with_it_and_an_older_link_s_never_replaces_it() -> None:
    """The S a block names is taken with it, and an older S held later never replaces it."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend, held={"summary": part("summary", 1, S1, session=None)})
    writer.parts_changed(
        {"summary": part("summary", 1, S1, session=None), "block": block_part(3, "cut at S2", s=S2)}
    )
    assert writer.view.s == S2
    writer.parts_changed(
        {"summary": part("summary", 9, S1, session=None), "block": block_part(3, "cut at S2", s=S2)}
    )
    assert writer.view.s == S2


@pytest.mark.asyncio
async def test_the_catch_up_goes_at_once_and_an_unmarked_block_waits_for_the_next_front_write():
    """A catch-up block writes the front at once; an unmarked block waits, even past a done."""
    writer, backend, _, measured, _ = _writer()
    await _open(writer, backend)
    writer.parts_changed({"block": block_part(2, "## Your memory\nmore", top=5)})
    await _settle()
    await writer.at_done()
    assert backend.updates() == []  # no front write for an unmarked block, even at a done
    writer.parts_changed({"block": block_part(3, "## Your memory\nmore still", top=6, catch_up=6)})
    await _settle()
    assert backend.updates() == [compose_front(writer.view)] and measured == ["reset"]


@pytest.mark.asyncio
async def test_a_drops_items_go_after_the_block_that_holds_them() -> None:
    """A drop's deletes wait for the block through the dropped item, then follow its write."""
    writer, backend, prune, _, _ = _writer()
    await _open(writer, backend)
    writer.report_drop("u7")
    writer.parts_changed({"block": block_part(2, "## Your memory\nold", top=1)})
    await writer.send("a part changed")
    assert ("delete_before", "u7") not in backend.wire
    writer.parts_changed(
        {"block": block_part(3, "## Your memory\nthrough u7", top=7, through="u7")}
    )
    await _settle()
    kinds = [kind for kind, _ in backend.wire]
    assert kinds[-2:] == ["update", "delete_before"] and prune.calls[-1] == ("u7", True, None)
    assert not writer.drop_pending()


@pytest.mark.asyncio
async def test_a_new_session_spends_s_deletes_and_drops_a_pending_drop() -> None:
    """A session whose header has S deletes nothing for it, and forgets a pending drop."""
    writer, backend, prune, _, _ = _writer()
    writer.report_drop("u1")
    await _open(writer, backend, header={"top": 1, "s": S1})
    await writer.send("x")
    assert prune.calls == [] and not writer.drop_pending()


@pytest.mark.asyncio
async def test_a_failed_front_write_is_logged_never_raised_and_deletes_nothing() -> None:
    """A failed front write is logged, not raised, and its deletes are not sent."""
    writer, backend, prune, _, _ = _writer()
    await _open(writer, backend)

    async def fail(**_session: object) -> None:
        raise RuntimeError("closed")

    backend.session.update = fail
    writer.parts_changed({"summary": part("summary", 2, S1, session=None)})
    await _settle()
    assert prune.calls == [] and writer.front_sent != compose_front(writer.view)


def test_a_reported_drop_with_no_block_is_let_go() -> None:
    """A drop no block arrives for is let go after DROP_WAIT_SECONDS."""
    writer, _, _, _, clock = _writer()
    writer.report_drop("u4")
    clock.now += DROP_WAIT_SECONDS - 1
    assert writer.drop_pending()
    clock.now += 2
    assert not writer.drop_pending()


@pytest.mark.asyncio
async def test_a_part_between_the_read_and_the_open_goes_in_a_second_write() -> None:
    """The handler sets its connection only after the open, so that write uses the one opening."""
    backend = Backend()
    writer = InstructionsWriter(Prune(backend), connection=lambda: None)
    backend.writer = writer
    text = writer.connect(SESSION, "BASE", "## Your memory\nold turns", {"top": 1}, {})
    writer.view = replace(writer.view, s=S1)  # a part taken between the read and the write
    await writer.open(backend, {"type": "realtime", "instructions": text})
    assert backend.updates() == [text, compose_front(writer.view)]


@pytest.mark.asyncio
async def test_a_wanted_front_goes_at_the_next_done() -> None:
    """After `want`, a changed front is written at the next done and not before."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    writer.parts_changed({"block": block_part(2, "## Your memory\nnew")})
    writer.want("a session opened on a live connection")
    await _settle()
    assert backend.updates() == []
    await writer.at_done()
    assert backend.updates() == [compose_front(writer.view)]


@pytest.mark.asyncio
async def test_per_turn_changes_never_write_the_front() -> None:
    """FrontStable: what changes from turn to turn, dones and own creates touch only the tail."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    await writer.turn_started("i1", "i0")
    writer.parts_changed(
        {"messages": part("messages", 2, [HI], session=None), "line": line_part(1, "i0")}
    )
    writer.parts_changed(
        {"now": now_part(1, speaker={"text": "Ada is speaking to you.", "at": SESSION + 1})}
    )
    await _settle()
    writer.turn_ended("i1", text=True)
    await writer.at_done()
    await writer.before_own_create(note=NOTE)
    await writer.at_empty_end("i2", "an empty end")
    assert backend.updates() == []
    assert backend.tail_ops()


def test_a_tail_id_is_the_writers_own_and_never_a_persons_item() -> None:
    """Only ids with the writer's prefix are tail ids."""
    assert is_tail_item("tail_0123") and not is_tail_item("item_C9x") and not is_tail_item(None)


@pytest.mark.asyncio
async def test_every_speech_started_replaces_the_tail_with_a_new_writer_id() -> None:
    """Each speech_started replaces the tail, unchanged too, and leaves the drop measure alone."""
    writer, backend, _, measured, _ = _writer()
    await _open(writer, backend)
    await writer.turn_started("i1", None)
    await writer.turn_started("i2", "i1")  # unchanged text: replaced all the same
    assert backend.tail_ops() == ["create", "delete", "create"]
    assert len(backend.tails()) == 1 and backend.tails()[0] == writer.tail.current
    assert measured == []  # a tail op never starts the drop detector's measure again


@pytest.mark.asyncio
async def test_a_line_taken_in_an_open_turn_replaces_the_tail_at_once_and_its_done_withdraws_it(
    caplog,
) -> None:
    """A line taken in an open turn goes into the tail at once; the reply's done takes it out."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    await writer.turn_started("i2", "i1")
    with caplog.at_level("INFO", logger=WRITER_LOGGER):
        writer.parts_changed({"line": line_part(1, "i1")})
        await _settle()
        assert ACT in backend.texts[backend.tails()[0]]
        writer.turn_ended("i2", text=True)
    assert "Moment line taken: call 1, v1, its turn open" in caplog.text
    assert "Moment line in time: v1" in caplog.text
    await writer.at_done()
    assert ACT not in backend.texts[backend.tails()[0]] and len(backend.tails()) == 1


@pytest.mark.asyncio
async def test_a_line_taken_before_its_turn_is_shown_at_its_speech_started() -> None:
    """A line taken with no turn open writes nothing until the next speech_started shows it."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    writer.parts_changed({"line": line_part(1, "i1")})
    await _settle()
    assert backend.tail_ops() == []  # no turn open: nothing written
    await writer.turn_started("i2", "i1")
    assert ACT in backend.texts[backend.tails()[0]]


@pytest.mark.asyncio
async def test_an_expired_line_is_not_shown_at_speech_started() -> None:
    """A line past its expiry is left out of the tail written at speech_started."""
    writer, backend, _, _, clock = _writer()
    await _open(writer, backend)
    writer.parts_changed({"line": line_part(1, "i1", expires_at=clock.now + 1)})
    clock.now += 2
    await writer.turn_started("i2", "i1")
    assert ACT not in backend.texts[backend.tails()[0]]


@pytest.mark.asyncio
async def test_a_part_changed_with_no_turn_open_waits_for_the_next_replacement() -> None:
    """A per-turn part changed with no turn open is written at the next replacement point."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    writer.parts_changed({"messages": part("messages", 2, [HI], session=None)})
    await _settle()
    assert backend.tail_ops() == []
    await writer.turn_started("i1", None)
    assert HI in backend.texts[backend.tails()[0]]


@pytest.mark.asyncio
async def test_a_silent_companions_just_now_is_dropped_at_its_expiry_in_an_open_turn() -> None:
    """The "just now" part past its expiry is taken out of the tail by the expiry timer."""
    writer, backend, _, measured, clock = _writer()
    await _open(writer, backend, held={"now": now_part(1, expires_at=clock.now + 0.01)})
    await writer.turn_started("i1", None)
    assert NOW_HEADING in backend.texts[backend.tails()[0]]
    backend.created.clear()
    clock.now += 1
    async with asyncio.timeout(10):
        await backend.created.wait()
    await _settle()
    assert NOW_HEADING not in backend.texts[backend.tails()[0]] and measured == []


@pytest.mark.asyncio
async def test_a_quiet_done_and_an_unchanged_own_create_send_nothing() -> None:
    """A done or own create with the tail unchanged and no stray sends no tail op."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    await writer.turn_started("i1", None)
    backend.wire.clear()
    await writer.at_done()
    assert await writer.before_own_create() is True
    assert backend.wire == []


@pytest.mark.asyncio
async def test_an_own_create_before_a_session_writes_nothing_and_says_so() -> None:
    """Before any session view, an own create writes nothing and returns False."""
    writer, backend, _, _, _ = _writer()
    assert await writer.before_own_create(note=NOTE) is False
    assert backend.wire == []


@pytest.mark.asyncio
async def test_a_failed_tail_op_is_logged_and_its_id_stays_held(caplog) -> None:
    """A failed create is logged, and its id stays held so the next replacement deletes it."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    await writer.turn_started("i1", None)
    first = writer.tail.current

    async def fail(**_kwargs) -> None:
        raise RuntimeError("closed")

    backend.conversation.item.create = fail
    with caplog.at_level("WARNING", logger=WRITER_LOGGER):
        await writer.turn_started("i2", None)
    assert "Tail not replaced (speech started)" in caplog.text
    assert first not in writer.tail.held  # its delete was answered "deleted"
    assert writer.tail.current in writer.tail.held  # the next replacement deletes it


@pytest.mark.asyncio
async def test_t_nostale_a_resumed_turn_before_his_reply_never_leaves_two_tails() -> None:
    """t_nostale_HB / t_norestart_HB: a resume closes his queued reply with no flush.

    The tail ops made while the reply was queued stay deferred; the resumed speech_started's ops
    apply at once, so its delete of the deferred tail is answered "not found". When the deferred
    create lands later, the next replacement deletes it again: the writer still holds its id.
    """
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    await writer.turn_started("i1", None)
    backend.deferring = True  # his reply to i1 is queued
    await writer.turn_started("i1b", None)  # the deferred pair: delete the first, create A
    deferred_tail = writer.tail.current
    backend.deferring = False  # the resume closed the queued reply; nothing flushed
    await writer.turn_started("i2", None)  # delete A: not found; create B
    assert backend.tails() == [writer.tail.current]  # the reply to i2 reads one tail
    backend.flush()  # a later reply's end applies the old pair: A lands beside B
    assert deferred_tail in backend.tails() and len(backend.tails()) == 2
    await writer.at_done()  # unchanged text, but another id is held: replaced
    assert backend.tails() == [writer.tail.current]
    assert set(writer.tail.held) == {writer.tail.current}


@pytest.mark.asyncio
async def test_t_nogiveup_a_tail_folded_by_compaction_is_let_go_at_the_deadline(caplog) -> None:
    """t_nogiveup_HD: compaction folds the tail, so its delete is answered "not found" for good.

    The deadline starts at the first "not found" and is never restarted by a later one, or an
    id deleted again at every turn would be held for ever.
    """
    writer, backend, _, _, clock = _writer()
    await _open(writer, backend)
    await writer.turn_started("i1", None)
    folded = writer.tail.current
    backend.chat.remove(folded)  # compaction folded it into its summary
    await writer.turn_started("i2", None)
    assert writer.tail.held[folded] == clock.now
    clock.now += NOT_FOUND_DEADLINE_SECONDS / 2
    await writer.turn_started("i3", None)  # deleted again, answered "not found" again
    assert writer.tail.held[folded] == clock.now - NOT_FOUND_DEADLINE_SECONDS / 2
    clock.now += NOT_FOUND_DEADLINE_SECONDS / 2 + 1
    with caplog.at_level("INFO", logger=WRITER_LOGGER):
        await writer.turn_started("i4", None)
    assert folded not in writer.tail.held and set(writer.tail.held) == {writer.tail.current}
    assert "Tail id let go: not found" in caplog.text
    assert ("delete", folded) not in backend.wire[-2:]


@pytest.mark.asyncio
async def test_a_folded_tail_held_to_its_deadline_costs_no_tail_op_at_a_done_or_a_follow_up():
    """TailKeepsPrefetch: an id held only for its "not found" deadline is no second tail.

    Only a create that landed after its own delete is one, and only that replaces an unchanged
    tail at a done or before the fork's own create.
    """
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    await writer.turn_started("i1", None)
    backend.chat.remove(writer.tail.current)  # compaction folded it
    await writer.turn_started("i2", None)  # its delete: not found
    backend.wire.clear()
    await writer.at_done()
    await writer.before_own_create()  # the tool's follow-up
    assert backend.wire == []


@pytest.mark.asyncio
async def test_a_create_landing_after_its_id_was_let_go_is_deleted_at_the_next_replacement():
    """An orphan tail: its create lands after its id was let go at the deadline.

    A resume left its create deferred, its delete was answered "not found", and the id was let
    go 60 s later; when the create lands, its echo holds the id again as a stray.
    """
    writer, backend, _, _, clock = _writer()
    await _open(writer, backend)
    await writer.turn_started("i1", None)
    backend.deferring = True
    await writer.turn_started("i2", None)  # delete the first, create the orphan: deferred
    orphan = writer.tail.current
    backend.deferring = False  # the resume closed the queued reply; nothing flushed
    await writer.turn_started("i3", None)  # the orphan's delete: not found
    clock.now += NOT_FOUND_DEADLINE_SECONDS + 1
    await writer.turn_started("i4", None)  # the orphan's id let go
    assert orphan not in writer.tail.held
    backend.flush()  # a later response's end applies its create
    assert orphan in backend.tails() and orphan in writer.tail.strays
    await writer.at_done()
    assert backend.tails() == [writer.tail.current]


@pytest.mark.asyncio
async def test_t_echo_a_tail_delete_never_names_a_persons_item() -> None:
    """t_echo_HA: the tail's id is the writer's, never taken from the next created echo."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    await writer.turn_started("i1", None)
    writer.tail_created("item_person_1")  # the person's own item, echoed
    await writer.turn_started("i2", None)
    deleted = [item_id for kind, item_id in backend.wire if kind == "delete"]
    assert deleted and all(is_tail_item(item_id) for item_id in deleted)


@pytest.mark.asyncio
async def test_a_false_start_withdraws_the_line_and_the_re_create_reads_none() -> None:
    """An empty transcript after a speech_started: the line goes, and one tail is read."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend, held={"line": line_part(1, "i1")})
    await writer.turn_started("i2", "i1")
    assert ACT in backend.texts[backend.tails()[0]]
    assert await writer.at_empty_end("i2", "an empty end") is True
    await writer.before_own_create()
    assert len(backend.tails()) == 1 and ACT not in backend.texts[backend.tails()[0]]


@pytest.mark.asyncio
async def test_t_nodone_a_tool_follow_up_after_the_done_sends_no_tail_op() -> None:
    """t_nodone_HT (TailKeepsPrefetch): the done's replacement leaves the follow-up nothing to do.

    Any item op discards the backend's prefetch of the follow-up.
    """
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend, held={"line": line_part(1, "i1")})
    await writer.turn_started("i2", "i1")
    writer.turn_ended("i2", text=True)
    await writer.at_done()  # his reply, which called a tool, is done: the line withdrawn
    backend.wire.clear()
    await writer.before_own_create()  # the tool's follow-up
    assert backend.wire == []


@pytest.mark.asyncio
async def test_t_nodone_a_say_in_an_open_turn_gives_the_line_back_at_its_done() -> None:
    """t_nodone_HA (LineReaches): a say takes the line out, and its done puts it back."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend, held={"line": line_part(1, "i1")})
    await writer.turn_started("i2", "i1")
    await writer.before_own_create()  # the say's create
    assert ACT not in backend.texts[backend.tails()[0]]
    await writer.at_done()  # the say's done, the turn still open
    assert ACT in backend.texts[backend.tails()[0]] and len(backend.tails()) == 1


@pytest.mark.asyncio
async def test_a_reconnect_starts_with_no_tail_and_deletes_nothing_of_the_last_session() -> None:
    """A new session starts with no tail ids held: nothing of the dropped session is deleted."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    await writer.turn_started("i1", None)
    backend.deferring = True
    await writer.turn_started("i2", None)  # ops the dropped session never applies
    fresh = Backend()
    fresh.writer = writer
    writer._connection = lambda: fresh
    await _open(writer, fresh)
    await writer.turn_started("j1", None)
    assert fresh.tail_ops() == ["create"] and fresh.tails() == [writer.tail.current]
