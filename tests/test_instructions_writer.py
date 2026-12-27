"""The writer of his instructions and the tail.

The pytest scenarios follow the model's counterexamples for ticket 333 in the companion's
docs/formal/conversation-d/model.md; the Hypothesis properties run on the real compose functions.
"""

from __future__ import annotations

import ast
import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reachy_mini_conversation_app import instructions_writer as iw
from reachy_mini_conversation_app.huggingface_realtime import MISSED_CALL_NOTE

SESSION = 5.0
S1 = {"version": 10.0, "row": 2, "up_to": 1000.0, "text": "Alli asked about ferries.", "cut": "u2"}
S2 = {"version": 20.0, "row": 4, "up_to": 2000.0, "text": "Then about the bus.", "cut": "u3"}
HI = "(a thought from Alli, answered) hi / (your reply) hello"
ACT = "If she answers, react to it first."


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
        self.writer: iw.InstructionsWriter | None = None

        async def update(session: dict) -> None:
            self.wire.append(("update", session.get("instructions")))

        async def create(item: dict) -> None:
            self.wire.append(("create", item["id"]))
            self._op("create", {"item": item})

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
        return [item_id for item_id in self.chat if iw.is_tail_item(item_id)]

    def tail_ops(self) -> list[str]:
        """Return the kinds of the tail ops sent, in order."""
        return [
            kind for kind, item_id in self.wire if kind != "update" and iw.is_tail_item(item_id)
        ]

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


def _part(name: str, version: int, value: object, session: float | None = SESSION, expires_at=None):
    return SimpleNamespace(
        name=name, version=version, value=value, session=session, expires_at=expires_at
    )


def _block(
    version: int, text: str, *, s=None, top=1, through=None, catch_up=None
) -> SimpleNamespace:
    value = {"text": text, "top": top, "through": through, "s": s, "catch_up": catch_up}
    return _part("block", version, value)


def _line(version: int, item: str, text: str = ACT, expires_at=None) -> SimpleNamespace:
    return _part(
        "line",
        version,
        {"item": item, "call": 1, "text": text},
        session=None,
        expires_at=expires_at,
    )


def _now(
    version: int,
    *,
    speaker=None,
    here=(),
    lines=(),
    time="It's noon.",
    agenda=None,
    expires_at=None,
):
    value = {
        "time": time,
        "here": list(here),
        "speaker": speaker,
        "lines": list(lines),
        "agenda": None if agenda is None else list(agenda),
        "at_mono": 4.0,
    }
    return _part("now", version, value, session=None, expires_at=expires_at)


def _writer() -> tuple[iw.InstructionsWriter, Backend, Prune, list[str], Clock]:
    backend = Backend()
    prune = Prune(backend)
    measured: list[str] = []
    clock = Clock()
    writer = iw.InstructionsWriter(
        prune, connection=lambda: backend, clock=clock, on_sent=lambda: measured.append("reset")
    )
    backend.writer = writer
    return writer, backend, prune, measured, clock


async def _open(
    writer: iw.InstructionsWriter, backend: Backend, header: dict | None = None, held=None
) -> None:
    text = writer.connect(
        SESSION, "BASE", "## Your memory\nold turns", header or {"top": 1}, held or {}
    )
    await writer.open(backend, {"type": "realtime", "instructions": text})
    backend.wire.clear()


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


def _view(**fields) -> iw.View:
    block = iw.Block("## Your memory\nturns", 3, None, None, 1, 0.0)
    return replace(iw.View("BASE", SESSION, block, S1, 0.0), **fields)


# --- the front -------------------------------------------------------------------------------


def test_the_front_is_the_profile_then_the_block_then_s() -> None:
    """The front is the profile, the session block, then S, in that order."""
    assert (
        iw.compose_front(_view())
        == f"BASE\n\n## Your memory\nturns\n\n{iw.S_HEADING}\nAlli asked about ferries."
    )


@pytest.mark.asyncio
async def test_s_joins_the_front_at_once_before_its_deletes() -> None:
    """S joining writes the front at once, then deletes what S covers; each restarts the measure."""
    writer, backend, prune, measured, _ = _writer()
    await _open(backend=backend, writer=writer)
    writer.parts_changed({"summary": _part("summary", 2, S1, session=None)})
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
    assert backend.updates() == [iw.compose_front(writer.view)]


@pytest.mark.asyncio
async def test_an_older_or_another_sessions_block_is_never_taken_and_a_clear_of_s_goes_at_once() -> (
    None
):
    """A block older than the one held, or from another session, is ignored; S's clear writes the front."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    writer.parts_changed({"block": _block(5, "## Your memory\nfive")})
    writer.parts_changed({"block": _block(4, "## Your memory\nfour")})
    writer.parts_changed({"block": _part("block", 9, {"text": "other session"}, session=4.0)})
    assert writer.view.block.text == "## Your memory\nfive"
    writer.parts_changed({"summary": _part("summary", 6, S1, session=None)})
    await _settle()
    writer.parts_changed(
        {"summary": _part("summary", 7, {"version": 15.0, "text": None}, session=None)}
    )
    await _settle()
    assert "Alli asked" not in backend.updates()[-1]


@pytest.mark.asyncio
async def test_the_s_a_block_names_joins_with_it_and_an_older_link_s_never_replaces_it() -> None:
    """The S a block names is taken with it, and a later link record with an older S never replaces it."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend, held={"summary": _part("summary", 1, S1, session=None)})
    writer.parts_changed(
        {"summary": _part("summary", 1, S1, session=None), "block": _block(3, "cut at S2", s=S2)}
    )
    assert writer.view.s == S2
    writer.parts_changed(
        {"summary": _part("summary", 9, S1, session=None), "block": _block(3, "cut at S2", s=S2)}
    )
    assert writer.view.s == S2


@pytest.mark.asyncio
async def test_the_catch_up_goes_at_once_and_an_unmarked_block_waits_for_the_next_front_write() -> (
    None
):
    """A catch-up block writes the front at once; an unmarked block waits, even past a done."""
    writer, backend, _, measured, _ = _writer()
    await _open(writer, backend)
    writer.parts_changed({"block": _block(2, "## Your memory\nmore", top=5)})
    await _settle()
    await writer.at_done()
    assert backend.updates() == []  # no front write for an unmarked block, even at a done
    writer.parts_changed({"block": _block(3, "## Your memory\nmore still", top=6, catch_up=6)})
    await _settle()
    assert backend.updates() == [iw.compose_front(writer.view)] and measured == ["reset"]


@pytest.mark.asyncio
async def test_a_drops_items_go_after_the_block_that_holds_them() -> None:
    """A drop's deletes wait for the block bounded through the dropped item, then follow its write."""
    writer, backend, prune, _, _ = _writer()
    await _open(writer, backend)
    writer.report_drop("u7")
    writer.parts_changed({"block": _block(2, "## Your memory\nold", top=1)})
    await writer.send("a part changed")
    assert ("delete_before", "u7") not in backend.wire
    writer.parts_changed({"block": _block(3, "## Your memory\nthrough u7", top=7, through="u7")})
    await _settle()
    kinds = [kind for kind, _ in backend.wire]
    assert kinds[-2:] == ["update", "delete_before"] and prune.calls[-1] == ("u7", True, None)
    assert not writer.drop_pending()


@pytest.mark.asyncio
async def test_a_new_session_spends_s_deletes_and_drops_a_pending_drop() -> None:
    """A session opened with S already in its header deletes nothing for it and forgets a pending drop."""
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

    async def fail(session: dict) -> None:
        raise RuntimeError("closed")

    backend.session.update = fail
    writer.parts_changed({"summary": _part("summary", 2, S1, session=None)})
    await _settle()
    assert prune.calls == [] and writer.front_sent != iw.compose_front(writer.view)


def test_a_reported_drop_with_no_block_is_let_go() -> None:
    """A drop no block arrives for is let go after DROP_WAIT_SECONDS."""
    writer, _, _, _, clock = _writer()
    writer.report_drop("u4")
    clock.now += iw.DROP_WAIT_SECONDS - 1
    assert writer.drop_pending()
    clock.now += 2
    assert not writer.drop_pending()


@pytest.mark.asyncio
async def test_a_part_between_the_read_and_the_open_goes_in_a_second_write_on_the_opening_connection() -> (
    None
):
    """The handler sets its connection only after the open, so that write uses the one opening."""
    backend = Backend()
    writer = iw.InstructionsWriter(Prune(backend), connection=lambda: None)
    backend.writer = writer
    text = writer.connect(SESSION, "BASE", "## Your memory\nold turns", {"top": 1}, {})
    writer.view = replace(writer.view, s=S1)  # a part taken between the read and the write
    await writer.open(backend, {"type": "realtime", "instructions": text})
    assert backend.updates() == [text, iw.compose_front(writer.view)]


@pytest.mark.asyncio
async def test_a_wanted_front_goes_at_the_next_done() -> None:
    """After `want`, a changed front is written at the next done and not before."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    writer.parts_changed({"block": _block(2, "## Your memory\nnew")})
    writer.want("a session opened on a live connection")
    await _settle()
    assert backend.updates() == []
    await writer.at_done()
    assert backend.updates() == [iw.compose_front(writer.view)]


@pytest.mark.asyncio
async def test_per_turn_changes_never_write_the_front() -> None:
    """FrontStable: messages, "just now", the line, turns, dones and own creates touch only the tail."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    await writer.turn_started("i1", "i0")
    writer.parts_changed(
        {"messages": _part("messages", 2, [HI], session=None), "line": _line(1, "i0")}
    )
    writer.parts_changed(
        {"now": _now(1, speaker={"text": "Ada is speaking to you.", "at": SESSION + 1})}
    )
    await _settle()
    writer.turn_ended("i1", text=True)
    await writer.at_done()
    await writer.before_own_create(note=MISSED_CALL_NOTE)
    await writer.at_empty_end("i2", "an empty end")
    assert backend.updates() == []
    assert backend.tail_ops()


def test_nothing_else_sends_his_session_instructions() -> None:
    """Only the writer sends session instructions."""
    src = Path(iw.__file__).parent
    others = []
    for path in sorted(src.rglob("*.py")):
        if path.name == "instructions_writer.py":
            continue
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                func = getattr(node, "func", None)
                if (
                    isinstance(node, ast.Call)
                    and isinstance(func, ast.Attribute)
                    and func.attr == "update"
                    and isinstance(func.value, ast.Attribute)
                    and func.value.attr == "session"
                ):
                    segment = ast.get_source_segment(text, node) or ""
                    others.append((path.name, fn.name, "instructions" in segment))
    assert others == []


# --- the tail's text -----------------------------------------------------------------------------


def test_the_tail_is_the_heading_messages_just_now_the_cue_a_note_then_the_line() -> None:
    """The tail's sections come in a fixed order between its heading and its end line."""
    now = iw.Now(
        _now(1, speaker={"text": "Ada is speaking to you.", "at": SESSION}, here=["Ada is here."],
             agenda=["A timer, due today 16:05."], lines=["You're bright."]).value,
        1,
        None,
    )  # fmt: skip
    line = iw.Line("i1", 1, ACT, 1, None, 0.0)
    view = _view(messages=(HI,), now=now, line=line, memories=(MEMORY,), open_item="i2", heard="i1")
    assert iw.compose_tail(view, note="NOTE") == (
        f"{iw.TAIL_HEADING}\n\n{iw.MESSAGES_HEADING}\n{HI}\n\n"
        f"{iw.NOW_HEADING}\nIt's noon.\nAda is here.\nAda is speaking to you.\nA timer, due today 16:05.\n"
        f"You're bright.\n\n{iw.MEMORIES_HEADING}\n{MEMORY}\n\n{iw.RECALL_CUE}\n\nNOTE\n\n{iw.LINE_HEADING}\n{ACT}\n\n{iw.TAIL_END}"
    )


def test_a_tail_with_no_parts_is_never_empty() -> None:
    """With no per-turn parts the tail is its heading, the recall cue and its end line."""
    assert iw.compose_tail(_view()) == f"{iw.TAIL_HEADING}\n\n{iw.RECALL_CUE}\n\n{iw.TAIL_END}"


MEMORY = "- Ada keeps bees (Matt told you, 2026-11-02)"


def test_the_memories_part_is_taken_only_for_its_own_session() -> None:
    """A memories part looked up for another session, or with no session, is never shown."""
    assert iw.part_memories(_part("memories", 3, [MEMORY], session=SESSION), SESSION) == (MEMORY,)
    assert iw.part_memories(_part("memories", 3, [MEMORY], session=SESSION - 1), SESSION) == ()
    assert iw.part_memories(_part("memories", 3, [MEMORY], session=None), SESSION) == ()
    assert iw.part_memories(_part("memories", 3, None, session=SESSION), SESSION) == ()


def test_a_take_holds_the_sessions_memories_and_writes_no_front() -> None:
    """The memories part reaches the view's tail, and taking it is no reason to write the front."""
    view, reasons = iw.take(_view(), {"memories": _part("memories", 4, [MEMORY])}, 1.0)
    assert view.memories == (MEMORY,) and reasons == []
    assert MEMORY in iw.compose_tail(view)


def test_only_lines_of_text_are_taken_from_the_messages_part() -> None:
    """The messages part yields only non-blank strings from a list."""
    assert iw.part_messages(_part("messages", 2, [HI, "", "   ", 3, None, ["x"]])) == (HI,)
    assert iw.part_messages(_part("messages", 2, {"lines": [HI]})) == ()
    assert iw.part_messages(None) == ()


def test_an_older_sessions_speaker_is_never_shown() -> None:
    """A speaker line stamped before the session's start is left out of the tail."""
    old = iw.Now(
        _now(1, speaker={"text": "Ada is speaking to you.", "at": SESSION - 0.5}).value, 1, None
    )
    assert "Ada" not in iw.compose_tail(_view(now=old))
    fresh = iw.Now(
        _now(2, speaker={"text": "Ada is speaking to you.", "at": SESSION}).value, 2, None
    )
    assert "Ada is speaking to you." in iw.compose_tail(_view(now=fresh))


def test_a_line_shows_only_while_a_turn_is_open_and_keyed_by_the_heard_item() -> None:
    """The moment's line shows only in an open turn that follows the item it was written for."""
    line = iw.Line("i1", 1, ACT, 1, None, 0.0)
    assert ACT in iw.compose_tail(_view(line=line, open_item="i2", heard="i1"))
    assert ACT not in iw.compose_tail(
        _view(line=line, open_item=None, heard="i1")
    )  # its turn ended
    assert ACT not in iw.compose_tail(
        _view(line=line, open_item="i3", heard="i2")
    )  # an older exchange


def test_a_tail_id_is_the_writers_own_and_never_a_persons_item() -> None:
    """Only ids with the writer's prefix are tail ids."""
    assert (
        iw.is_tail_item("tail_0123")
        and not iw.is_tail_item("item_C9x")
        and not iw.is_tail_item(None)
    )


# --- when the tail is replaced -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_every_speech_started_replaces_the_tail_with_a_new_writer_id() -> None:
    """Each speech_started replaces the tail, unchanged or not, and never restarts the drop measure."""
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
    with caplog.at_level("INFO", logger=iw.__name__):
        writer.parts_changed({"line": _line(1, "i1")})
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
    writer.parts_changed({"line": _line(1, "i1")})
    await _settle()
    assert backend.tail_ops() == []  # no turn open: nothing written
    await writer.turn_started("i2", "i1")
    assert ACT in backend.texts[backend.tails()[0]]


@pytest.mark.asyncio
async def test_an_expired_line_is_not_shown_at_speech_started() -> None:
    """A line past its expiry is left out of the tail written at speech_started."""
    writer, backend, _, _, clock = _writer()
    await _open(writer, backend)
    writer.parts_changed({"line": _line(1, "i1", expires_at=clock.now + 1)})
    clock.now += 2
    await writer.turn_started("i2", "i1")
    assert ACT not in backend.texts[backend.tails()[0]]


@pytest.mark.asyncio
async def test_a_part_changed_with_no_turn_open_waits_for_the_next_replacement() -> None:
    """A per-turn part changed with no turn open is written at the next replacement point."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend)
    writer.parts_changed({"messages": _part("messages", 2, [HI], session=None)})
    await _settle()
    assert backend.tail_ops() == []
    await writer.turn_started("i1", None)
    assert HI in backend.texts[backend.tails()[0]]


@pytest.mark.asyncio
async def test_a_silent_companions_just_now_is_dropped_at_its_expiry_in_an_open_turn() -> None:
    """The "just now" part past its expiry is taken out of the tail by the expiry timer."""
    import time

    writer, backend, _, measured, _ = _writer()
    writer.clock = time.monotonic
    await _open(writer, backend, held={"now": _now(1, expires_at=time.monotonic() + 0.05)})
    await writer.turn_started("i1", None)
    assert iw.NOW_HEADING in backend.texts[backend.tails()[0]]
    await asyncio.sleep(0.1)
    await _settle()
    assert iw.NOW_HEADING not in backend.texts[backend.tails()[0]] and measured == []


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
    assert await writer.before_own_create(note=MISSED_CALL_NOTE) is False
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
    with caplog.at_level("WARNING", logger=iw.__name__):
        await writer.turn_started("i2", None)
    assert "Tail not replaced (speech started)" in caplog.text
    assert first not in writer.tail.held  # its delete was answered "deleted"
    assert writer.tail.current in writer.tail.held  # the next replacement deletes it


# --- the model's counterexamples (ticket 333) ------------------------------------------------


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
    clock.now += iw.NOT_FOUND_DEADLINE_SECONDS / 2
    await writer.turn_started("i3", None)  # deleted again, answered "not found" again
    assert writer.tail.held[folded] == clock.now - iw.NOT_FOUND_DEADLINE_SECONDS / 2
    clock.now += iw.NOT_FOUND_DEADLINE_SECONDS / 2 + 1
    with caplog.at_level("INFO", logger=iw.__name__):
        await writer.turn_started("i4", None)
    assert folded not in writer.tail.held and set(writer.tail.held) == {writer.tail.current}
    assert "Tail id let go: not found" in caplog.text
    assert ("delete", folded) not in backend.wire[-2:]


@pytest.mark.asyncio
async def test_a_folded_tail_held_to_its_deadline_costs_no_tail_op_at_a_done_or_a_follow_up() -> (
    None
):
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
async def test_a_create_landing_after_its_id_was_let_go_is_deleted_at_the_next_replacement() -> (
    None
):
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
    clock.now += iw.NOT_FOUND_DEADLINE_SECONDS + 1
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
    assert deleted and all(iw.is_tail_item(item_id) for item_id in deleted)


@pytest.mark.asyncio
async def test_a_false_start_withdraws_the_line_and_the_re_create_reads_none() -> None:
    """A speech_started with an empty transcript: the line goes, and the re-create reads one tail."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend, held={"line": _line(1, "i1")})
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
    await _open(writer, backend, held={"line": _line(1, "i1")})
    await writer.turn_started("i2", "i1")
    writer.turn_ended("i2", text=True)
    await writer.at_done()  # his reply, which called a tool, is done: the line withdrawn
    backend.wire.clear()
    await writer.before_own_create()  # the tool's follow-up
    assert backend.wire == []


@pytest.mark.asyncio
async def test_t_nodone_a_say_in_an_open_turn_gives_the_line_back_at_its_done() -> None:
    """t_nodone_HA (LineReaches): a say() takes the line out; its done puts it back for the reply."""
    writer, backend, _, _, _ = _writer()
    await _open(writer, backend, held={"line": _line(1, "i1")})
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


# --- the properties: on the real compose functions ------------------------------------------

# The parts' real ranges, from the companion: "just now" is cut at 1,000 characters (awareness
# settings' now_chars), the agenda left out; the agenda shows at most 5 rows (reminder_words
# AGENDA_ROWS) and a count line; at most 5 answered messages of 300 characters each
# (answered_messages MAX, LINE_MAX); the moment's line is capped at 140 (moment_thinker LINE_MAX);
# the memories at most 5 lines in 875 characters (memories_part's settings' ranges).
NOW_CHARS = 1000
MEMORY_LINES = 5
MEMORY_CHARS = 875
AGENDA_LINES = 6
AGENDA_LINE_CHARS = 80
MESSAGES = 5
MESSAGE_CHARS = 300
LINE_CHARS = 140

_words = st.text(
    alphabet=st.characters(min_codepoint=33, max_codepoint=126), min_size=1, max_size=40
)


def _sentence(max_chars: int) -> st.SearchStrategy[str]:
    return (
        st.lists(_words, min_size=1, max_size=40)
        .map(" ".join)
        .map(lambda text: text[:max_chars].strip())
        .filter(bool)
    )


@st.composite
def _per_turn_parts(draw) -> dict:
    """Draw "just now", the messages, a line and the turn's keys, each within its real range."""
    now_lines, budget = [], NOW_CHARS
    for _ in range(draw(st.integers(0, 12))):
        if budget < 2:
            break
        text = draw(_sentence(min(budget - 1, 200)))
        now_lines.append(text)
        budget -= len(text) + 1
    time_line, here, lines = (now_lines[:1] or [None])[0], now_lines[1:4], now_lines[4:]
    speaker_at = draw(st.sampled_from([SESSION - 1.0, SESSION, SESSION + 1.0]))
    speaker = draw(st.none() | _sentence(100).map(lambda text: {"text": text, "at": speaker_at}))
    agenda = draw(st.lists(_sentence(AGENDA_LINE_CHARS), max_size=AGENDA_LINES))
    value = {"time": time_line, "here": here, "speaker": speaker, "lines": lines, "agenda": agenda}
    memories, memory_budget = [], MEMORY_CHARS
    for _ in range(draw(st.integers(0, MEMORY_LINES))):
        if memory_budget < 2:
            break
        text = draw(_sentence(memory_budget - 1))
        memories.append(text)
        memory_budget -= len(text) + 1
    has_now = draw(st.booleans())
    line_item = draw(st.sampled_from(["i1", "i9"]))
    return {
        "now": iw.Now(value, 1, None) if has_now else None,
        "messages": tuple(draw(st.lists(_sentence(MESSAGE_CHARS), max_size=MESSAGES))),
        "line": draw(
            st.none()
            | _sentence(LINE_CHARS).map(lambda text: iw.Line(line_item, 1, text, 1, None, 0.0))
        ),
        "memories": tuple(memories),
        "open_item": draw(st.none() | st.just("i2")),
        "heard": "i1",
    }


@settings(max_examples=100, deadline=None)
@given(parts=_per_turn_parts(), other=_per_turn_parts())
def test_property_the_front_is_byte_identical_for_any_per_turn_parts(
    parts: dict, other: dict
) -> None:
    """FrontStable: no per-turn part changes the front's bytes."""
    assert (
        iw.compose_front(_view(**parts))
        == iw.compose_front(_view(**other))
        == iw.compose_front(_view())
    )


@settings(max_examples=100, deadline=None)
@given(parts=_per_turn_parts(), note=st.none() | st.just(MISSED_CALL_NOTE))
def test_property_every_per_turn_part_given_appears_in_the_tail(
    parts: dict, note: str | None
) -> None:
    """Every per-turn part given appears in the tail, and a part not given leaves no section."""
    view = _view(**parts)
    tail = iw.compose_tail(view, note=note)
    assert tail.startswith(iw.TAIL_HEADING) and tail.endswith(iw.TAIL_END) and iw.RECALL_CUE in tail
    assert all(message in tail for message in view.messages)
    assert all(memory in tail for memory in view.memories)
    if not view.memories:
        assert iw.MEMORIES_HEADING not in tail
    if view.now is not None:
        value = view.now.value
        given_lines = [value["time"] or "", *value["here"], *value["agenda"], *value["lines"]]
        assert all(line in tail for line in given_lines)
        speaker = value["speaker"]
        if speaker is not None and speaker["at"] >= SESSION:
            assert speaker["text"] in tail
    if view.line is not None and view.open_item is not None and view.line.item == view.heard:
        assert tail.endswith(f"{iw.LINE_HEADING}\n{view.line.text}\n\n{iw.TAIL_END}")
    else:
        assert iw.LINE_HEADING not in tail
    if not view.messages:
        assert iw.MESSAGES_HEADING not in tail
    if view.now is None:
        assert iw.NOW_HEADING not in tail
    assert (MISSED_CALL_NOTE in tail) == (note is not None)


@settings(max_examples=100, deadline=None)
@given(parts=_per_turn_parts())
def test_property_the_tail_stays_within_its_token_budget(parts: dict) -> None:
    """The tail stays within TAIL_TOKEN_BUDGET over the parts' real ranges, with the nudge's note."""
    tail = iw.compose_tail(_view(**parts), note=MISSED_CALL_NOTE)
    assert iw.tail_tokens(tail) <= iw.TAIL_TOKEN_BUDGET


def test_the_tail_at_the_ranges_ends_is_within_its_token_budget() -> None:
    """The tail with every part at its range's end stays within TAIL_TOKEN_BUDGET."""
    now = {
        "time": "t" * 40,
        "here": ["h" * 80] * 3,
        "speaker": {"text": "s" * 100, "at": SESSION},
        "lines": ["l" * 99] * 6,
        "agenda": ["a" * AGENDA_LINE_CHARS] * AGENDA_LINES,
    }
    assert (
        sum(
            len(text) + 1
            for text in [now["time"], *now["here"], now["speaker"]["text"], *now["lines"]]
        )
        <= NOW_CHARS
    )
    view = _view(
        now=iw.Now(now, 1, None),
        messages=("m" * MESSAGE_CHARS,) * MESSAGES,
        memories=("r" * (MEMORY_CHARS // MEMORY_LINES - 1),) * MEMORY_LINES,
        line=iw.Line("i1", 1, "x" * LINE_CHARS, 1, None, 0.0),
        open_item="i2",
        heard="i1",
    )
    assert iw.tail_tokens(iw.compose_tail(view, note=MISSED_CALL_NOTE)) <= iw.TAIL_TOKEN_BUDGET
