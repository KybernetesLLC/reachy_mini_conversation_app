"""The reply queue: what holds a request back, what merges, and what becomes of one refused."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest
from reachy_companion.speech.speech_ports import ResponseRequest
from speech_parts_support import FakeConnection, in_instant_time, settle

from reachy_mini_conversation_app.reply_queue import (
    HOLD_SECONDS,
    MISSED_CALL_NOTE,
    REFUSALS_MAX,
    RETRY_SECONDS,
    ReplyQueue,
)
from reachy_mini_conversation_app.response_requests import (
    ANNOUNCEMENT,
    FILLER_TAG,
    THOUGHT_TAG,
    is_nudge,
    is_out_of_band,
    nudge_request,
    out_of_band_request,
    tagged,
    thought_id,
)
from reachy_mini_conversation_app.response_tracker import (
    RESPONSE_DEADLINE_SECONDS,
    ResponseTracker,
)

REPLY_SECONDS = 2.0  # how long the service takes over a reply


class _FakeWriter:
    """Notes each write among what is sent on the connection.

    Attributes:
        has_view: Whether a session's instructions were sent, so that a tail can be written.
        ended: The items whose turn it was told of.
    """

    def __init__(self, sent: list[tuple[str, Any]]) -> None:
        self._sent = sent
        self.has_view = True
        self.ended: list[str | None] = []

    async def before_own_create(self, *, note: str | None = None) -> bool:
        await asyncio.sleep(0)
        if self.has_view:
            self._sent.append(("tail", note))
        return self.has_view

    async def at_done(self) -> None:
        await asyncio.sleep(0)
        self._sent.append(("tail at done", None))

    def turn_ended(self, item: str | None) -> bool:
        self.ended.append(item)
        return True


class _Talk:
    """A queue with its sender running, on a service that makes each reply it is asked for."""

    def __init__(self) -> None:
        self.wire = FakeConnection()
        self.wire.on_create = self.reply_soon
        self.connection: FakeConnection | None = self.wire
        self.writer = _FakeWriter(self.wire.sent)
        self.tracker = ResponseTracker(
            self.writer,  # type: ignore[arg-type]  # the three writes used here
            end_turn=lambda item: self.queue.end_turn(item),
        )
        self.given_up: list[str] = []
        self.queue = ReplyQueue(
            self.tracker,
            self.writer,  # type: ignore[arg-type]  # as above
            connection=lambda: self.connection,
            give_up_thought=self.given_up.append,
        )
        self.replies = 0
        self._running: set[asyncio.Task[None]] = set()

    def start(self) -> None:
        """Run the sender."""
        self._keep(self.queue.send_waiting())

    def reply_soon(self, request: ResponseRequest) -> None:
        """Have the service answer a create, whose response begins once the create was sent."""
        asyncio.get_running_loop().call_soon(self.reply, request)

    def reply(self, request: ResponseRequest | None = None, item: str | None = None) -> None:
        """Have the service make a response, which ends after REPLY_SECONDS."""
        self._keep(self._finish(self.begin(request, item), request))

    def begin(self, request: ResponseRequest | None = None, item: str | None = None) -> str:
        """Have the service begin a response, whose done does not come; return its id."""
        self.replies += 1
        response, in_band = f"r{self.replies}", not is_out_of_band(request or {})
        self.tracker.created(response, heard_item=item, in_band=in_band)
        self.queue.response_created(in_band=in_band)
        return response

    async def _finish(self, response: str, request: ResponseRequest | None) -> None:
        await asyncio.sleep(REPLY_SECONDS)
        in_band = not is_out_of_band(request or {})
        await self.tracker.done(response, in_band=in_band)
        if in_band:
            self.queue.in_band_done()

    def _keep(self, work: Any) -> None:
        task = asyncio.ensure_future(work)
        self._running.add(task)
        task.add_done_callback(self._running.discard)


def _filler() -> ResponseRequest:
    return out_of_band_request(tagged(FILLER_TAG), ["audio"], "Say: hm.", [])


def _thought(thought: str = "t1") -> ResponseRequest:
    return out_of_band_request({**tagged(THOUGHT_TAG), THOUGHT_TAG: thought}, ["text"], None, [])


@pytest.fixture(autouse=True)
def _log_everything(caplog: Any) -> None:
    caplog.set_level(logging.INFO)


# --- one reply at a time -----------------------------------------------------------------------


@in_instant_time
async def test_each_request_waits_for_the_reply_before_it() -> None:
    talk = _Talk()
    talk.start()
    talk.queue.ask()
    await settle()
    talk.queue.ask()
    await settle()
    assert talk.wire.kinds() == ["tail", "create"]
    assert not talk.queue.is_empty

    await asyncio.sleep(REPLY_SECONDS)

    assert talk.wire.kinds() == ["tail", "create", "tail at done", "tail", "create"]
    assert talk.queue.creates_sent == 2


@in_instant_time
async def test_a_response_whose_done_is_lost_holds_the_next_only_to_its_deadline() -> None:
    talk = _Talk()
    talk.start()
    talk.begin(item="i1")
    talk.queue.ask()

    await asyncio.sleep(RESPONSE_DEADLINE_SECONDS - 1)
    assert talk.wire.sent == []
    await asyncio.sleep(1.1)

    assert talk.wire.kinds() == ["tail at done", "tail", "create"]


# --- requests that merge -----------------------------------------------------------------------


@in_instant_time
async def test_plain_requests_waiting_together_become_one_reply(caplog: Any) -> None:
    talk = _Talk()
    for _ in range(3):
        talk.queue.ask()
    talk.start()
    await asyncio.sleep(REPLY_SECONDS * 3)

    assert talk.wire.creates() == [{}]
    assert "response.create: merged 2 queued create(s) into the one being sent" in caplog.messages


@in_instant_time
async def test_a_queued_nudge_survives_a_plain_creates_merge() -> None:
    talk = _Talk()
    talk.queue.ask()
    talk.queue.ask(nudge_request())
    talk.queue.ask()
    talk.start()
    await asyncio.sleep(REPLY_SECONDS * 3)

    assert [is_nudge(request) for request in talk.wire.creates()] == [False, True]


@in_instant_time
async def test_a_plain_create_never_merges_a_queued_thought() -> None:
    """A filler merges into it, as he is about to speak anyway."""
    talk = _Talk()
    talk.queue.ask()
    talk.queue.ask(_thought())
    talk.queue.ask(_filler())
    talk.start()
    await asyncio.sleep(REPLY_SECONDS * 3)

    assert [thought_id(request) for request in talk.wire.creates()] == [None, "t1"]


# --- an announcement ---------------------------------------------------------------------------


@in_instant_time
async def test_an_announcement_is_added_just_before_its_create_and_never_merged() -> None:
    talk = _Talk()
    talk.queue.ask()
    talk.queue.ask({ANNOUNCEMENT: "Tea is ready."})
    talk.start()
    await asyncio.sleep(REPLY_SECONDS * 3)

    assert talk.wire.kinds()[-4:] == ["tail", "item", "create", "tail at done"]
    item = next(what for kind, what in talk.wire.sent if kind == "item")
    assert item["role"] == "user"
    assert item["content"] == [{"type": "input_text", "text": "Tea is ready."}]
    assert talk.wire.creates() == [{}, {}]


@in_instant_time
async def test_an_announcement_lets_a_released_follow_up_answer_first(caplog: Any) -> None:
    talk = _Talk()
    talk.queue.owe_output("c1")
    talk.queue.ask({ANNOUNCEMENT: "Tea is ready."})
    talk.start()
    await settle()

    talk.queue.ask_follow_up("weather")
    talk.queue.settle_output("c1")
    await asyncio.sleep(REPLY_SECONDS * 3)

    assert [kind for kind in talk.wire.kinds() if not kind.startswith("tail")] == [
        "create",
        "item",
        "create",
    ]
    assert "response.create sent (follow-up, attempt 1)" in caplog.messages
    assert "response.create sent (announcement, attempt 1)" in caplog.messages


@in_instant_time
async def test_an_announcement_that_cannot_be_added_is_dropped_and_the_next_goes(
    caplog: Any,
) -> None:
    talk = _Talk()
    talk.wire.failures["item"] = RuntimeError("no")
    talk.queue.ask({ANNOUNCEMENT: "Tea is ready."})
    talk.start()
    await settle()
    assert "Announcement dropped: its item could not be added (no)" in caplog.messages
    assert talk.wire.creates() == []

    talk.queue.ask()
    await settle()

    assert talk.wire.creates() == [{}]


# --- a tool output still owed ------------------------------------------------------------------


@in_instant_time
async def test_no_response_create_while_a_function_call_output_is_owed(caplog: Any) -> None:
    """The service refuses a create while any call lacks its output, so the last one releases it."""
    talk = _Talk()
    talk.queue.owe_output("c1")
    talk.queue.owe_output("c2")
    talk.queue.ask()
    talk.start()
    await asyncio.sleep(5)
    assert "response.create deferred: 2 function call output(s) owed" in caplog.messages

    talk.queue.settle_output("c1")
    await asyncio.sleep(5)
    assert talk.wire.sent == []

    talk.queue.settle_output("c2")
    await settle()
    assert talk.wire.creates() == [{}]


@in_instant_time
async def test_an_out_of_band_create_is_not_held_for_an_owed_output() -> None:
    talk = _Talk()
    talk.queue.owe_output("c1")
    talk.queue.ask(_filler())
    talk.start()
    await settle()

    assert talk.wire.creates() == [_filler()]


@in_instant_time
async def test_a_held_create_is_released_after_the_timeout(caplog: Any) -> None:
    talk = _Talk()
    talk.queue.owe_output("c1")
    talk.queue.ask()
    talk.start()

    await asyncio.sleep(HOLD_SECONDS - 1)
    assert talk.wire.sent == []
    await asyncio.sleep(1.1)

    assert talk.wire.creates() == [{}]
    assert "Function call outputs still owed after 30 s; sending response.create" in caplog.messages


@pytest.mark.parametrize("request_held", [{}, nudge_request()], ids=["a plain one", "the nudge"])
@in_instant_time
async def test_a_follow_up_queued_behind_a_held_request_merges_into_it(
    request_held: ResponseRequest,
) -> None:
    """The follow-up is queued before its output is settled, so the release finds it."""
    talk = _Talk()
    talk.queue.owe_output("c1")
    talk.queue.ask(request_held)
    talk.start()
    await settle()

    talk.queue.ask_follow_up("weather")
    talk.queue.settle_output("c1")
    await asyncio.sleep(REPLY_SECONDS * 3)

    assert talk.wire.creates() == [request_held]


# --- a newer turn holds the follow-up and the nudge --------------------------------------------


@pytest.mark.parametrize("reason", ["follow-up", "nudge"])
@in_instant_time
async def test_a_stale_follow_up_goes_after_an_empty_newer_turn(reason: str) -> None:
    """An empty turn makes no reply, so what waited still goes. Nothing is written until then."""
    talk = _Talk()
    talk.queue.speech_started("i2", is_reply_cut=False)
    _ask_as(talk, reason)
    talk.start()
    await asyncio.sleep(5)
    assert talk.wire.sent == []

    talk.queue.end_turn("i2")
    await settle()

    assert len(talk.wire.creates()) == 1


@in_instant_time
async def test_a_stale_follow_up_waits_for_the_newer_turns_end(caplog: Any) -> None:
    """The newer turn's reply carries the tool's answer, so the follow-up is dropped."""
    talk = _Talk()
    talk.queue.speech_started("i2", is_reply_cut=False)
    talk.queue.ask_follow_up("weather")
    talk.start()
    await settle()

    talk.reply(item="i2")
    await asyncio.sleep(REPLY_SECONDS * 3)

    assert talk.wire.kinds() == ["tail at done"]
    assert (
        "tool follow-up dropped: the newer turn's reply carried the tool's answer"
        in caplog.messages
    )


@in_instant_time
async def test_the_nudge_goes_after_the_newer_turns_reply() -> None:
    talk = _Talk()
    talk.queue.speech_started("i2", is_reply_cut=False)
    talk.queue.ask(nudge_request())
    talk.start()
    await settle()

    talk.reply(item="i2")
    await asyncio.sleep(REPLY_SECONDS * 3)

    assert talk.wire.sent[:3] == [
        ("tail at done", None),
        ("tail", MISSED_CALL_NOTE),
        ("create", nudge_request()),
    ]


@in_instant_time
async def test_a_stale_follow_up_at_its_deadline_withdraws_the_line_then_goes() -> None:
    talk = _Talk()
    talk.queue.speech_started("i2", is_reply_cut=False)
    talk.queue.ask_follow_up("weather")
    talk.start()

    await asyncio.sleep(HOLD_SECONDS + 0.1)

    assert talk.wire.kinds() == ["tail at done", "tail", "create"]
    assert talk.writer.ended == ["i2"]
    assert talk.queue.open_turn is None


@in_instant_time
async def test_a_plain_create_or_a_quiet_turn_is_not_held() -> None:
    talk = _Talk()
    talk.start()
    talk.queue.speech_started("i2", is_reply_cut=False)
    talk.queue.ask()
    await settle()
    assert talk.wire.creates() == [{}]

    talk.queue.end_turn("i2")
    talk.queue.ask_follow_up("weather")
    await asyncio.sleep(REPLY_SECONDS * 2)
    assert talk.wire.creates() == [{}, {}]


@in_instant_time
async def test_an_announcement_is_not_held_for_a_newer_turn() -> None:
    """Even with a follow-up behind it, which is held in its own turn."""
    talk = _Talk()
    talk.queue.speech_started("i2", is_reply_cut=False)
    talk.queue.ask({ANNOUNCEMENT: "Tea is ready."})
    talk.queue.ask_follow_up("weather")
    talk.start()
    await settle()

    assert talk.wire.kinds() == ["tail", "item", "create"]


def test_only_its_own_end_ends_a_turn() -> None:
    queue = _Talk().queue
    queue.speech_started("i1", is_reply_cut=False)
    queue.speech_started("i2", is_reply_cut=False)

    queue.end_turn("i1")
    queue.end_turn(None)
    assert queue.open_turn == "i2"
    queue.end_turn("i2")
    assert queue.open_turn is None


def _ask_as(talk: _Talk, reason: str) -> None:
    """Queue the follow-up or the nudge."""
    if reason == "nudge":
        talk.queue.ask(nudge_request())
    else:
        talk.queue.ask_follow_up("weather")


# --- the tail before a create ------------------------------------------------------------------


@in_instant_time
async def test_only_the_nudges_tail_carries_its_note() -> None:
    talk = _Talk()
    talk.queue.ask(nudge_request())
    talk.start()
    await settle()
    talk.queue.ask()
    await asyncio.sleep(REPLY_SECONDS * 2)

    assert [what for kind, what in talk.wire.sent if kind == "tail"] == [MISSED_CALL_NOTE, None]


@in_instant_time
async def test_an_out_of_band_create_writes_no_tail() -> None:
    talk = _Talk()
    talk.queue.ask(_filler())
    talk.start()
    await asyncio.sleep(REPLY_SECONDS * 2)

    assert talk.wire.sent == [("create", _filler())]


@in_instant_time
async def test_a_nudge_with_no_session_view_is_dropped(caplog: Any) -> None:
    """Its note could not reach him. A plain request needs no note, so it goes."""
    talk = _Talk()
    talk.writer.has_view = False
    talk.queue.ask(nudge_request())
    talk.start()
    await settle()
    assert talk.wire.sent == []
    assert "missed-call nudge dropped: no instructions sent yet" in caplog.messages

    talk.queue.ask()
    await settle()
    assert talk.wire.creates() == [{}]


# --- a create that is refused, or cannot be sent -----------------------------------------------


@in_instant_time
async def test_a_refused_create_is_sent_again_with_a_new_tail(caplog: Any) -> None:
    talk = _Talk()
    talk.wire.on_create = lambda _request: talk.tracker.create_refused()
    talk.queue.ask(nudge_request())
    talk.start()
    await settle()
    assert "response.create was rejected; retrying (1/5)" in caplog.messages
    assert len(talk.wire.creates()) == 1

    talk.wire.on_create = talk.reply_soon
    await asyncio.sleep(RETRY_SECONDS)

    assert talk.wire.sent[:4] == [
        ("tail", MISSED_CALL_NOTE),
        ("create", nudge_request()),
        ("tail", MISSED_CALL_NOTE),
        ("create", nudge_request()),
    ]


@in_instant_time
async def test_an_announcement_sent_again_is_added_once() -> None:
    talk = _Talk()
    talk.wire.on_create = lambda _request: talk.tracker.create_refused()
    talk.queue.ask({ANNOUNCEMENT: "Tea is ready."})
    talk.start()
    await settle()
    talk.wire.on_create = talk.reply_soon
    await asyncio.sleep(RETRY_SECONDS)

    assert talk.wire.kinds()[:5] == ["tail", "item", "create", "tail", "create"]


@in_instant_time
async def test_a_request_refused_too_often_is_given_up(caplog: Any) -> None:
    talk = _Talk()
    talk.wire.on_create = lambda _request: talk.tracker.create_refused()
    talk.queue.ask(_thought())
    talk.start()
    await asyncio.sleep(RETRY_SECONDS * 10)

    assert len(talk.wire.creates()) == REFUSALS_MAX
    assert "response.create rejected 5 times; giving up" in caplog.messages
    assert talk.given_up == ["t1"]


@in_instant_time
async def test_a_thought_whose_create_fails_is_given_up_and_the_next_request_goes(
    caplog: Any,
) -> None:
    talk = _Talk()
    talk.wire.failures["create"] = RuntimeError("closed")
    talk.queue.ask(_thought())
    talk.start()
    await settle()
    assert "_response_sender_loop: send failed: closed" in caplog.messages
    assert talk.given_up == ["t1"]

    del talk.wire.failures["create"]
    talk.queue.ask(_thought("t2"))
    await asyncio.sleep(REPLY_SECONDS * 2)
    assert talk.given_up == ["t1"]
    assert [thought_id(request) for request in talk.wire.creates()] == ["t2"]


@in_instant_time
async def test_a_thought_whose_own_done_is_lost_is_given_up(caplog: Any) -> None:
    talk = _Talk()
    talk.wire.on_create = talk.begin
    talk.queue.ask(_thought())
    talk.start()
    await asyncio.sleep(RESPONSE_DEADLINE_SECONDS + 1)

    assert talk.given_up == ["t1"]
    assert "Timed out waiting for response.done; assuming response completed" in caplog.messages


@in_instant_time
async def test_a_reconnect_before_the_done_gives_the_request_up(caplog: Any) -> None:
    talk = _Talk()
    talk.wire.on_create = talk.begin
    talk.queue.ask(_thought())
    talk.start()
    await settle()

    talk.connection = FakeConnection()
    talk.tracker.clear()
    await settle()

    assert talk.given_up == ["t1"]
    assert "The session ended before this create's response.done (a reconnect)" in caplog.messages


@in_instant_time
async def test_a_connection_that_closes_while_a_request_waits_drops_it() -> None:
    talk = _Talk()
    talk.queue.owe_output("c1")
    talk.queue.ask(_thought())
    talk.queue.ask()
    talk.start()
    await asyncio.sleep(REPLY_SECONDS * 2)  # the plain one is held for the output

    talk.connection = None
    talk.queue.settle_output("c1")
    await settle()

    assert [thought_id(request) for request in talk.wire.creates()] == ["t1"]


# --- a reply the service refused ---------------------------------------------------------------


def test_a_refusal_with_no_output_owed_is_never_retried() -> None:
    """Asked for again, it would be refused again for the rest of the session."""
    queue = _Talk().queue

    assert not queue.ask_after_refusal()
    assert queue.is_empty


def test_at_most_one_refused_reply_is_recovered_per_user_turn() -> None:
    queue = _Talk().queue
    queue.owe_output("c1")
    assert queue.ask_after_refusal()
    assert queue.ask_after_refusal()  # one is on its way
    assert queue.drop_waiting() == 1
    assert not queue.ask_after_refusal()

    queue.speech_started("i2", is_reply_cut=False)
    assert queue.ask_after_refusal()
    assert queue.drop_waiting() == 1


def test_an_output_owed_as_the_turn_began_counts_after_it_is_settled() -> None:
    queue = _Talk().queue
    queue.owe_output("c1")
    queue.speech_started("i2", is_reply_cut=False)
    queue.settle_output("c1")

    assert queue.ask_after_refusal()
    assert not queue.is_empty


@in_instant_time
async def test_a_sent_follow_up_that_is_refused_is_sent_again_once_the_output_is_in() -> None:
    """A follow-up that left the queue and was refused is not on its way."""
    talk = _Talk()
    talk.queue.owe_output("c1")
    talk.queue.ask_follow_up("weather")
    talk.queue.drop_waiting()  # as when the sender took it

    assert talk.queue.ask_after_refusal()
    assert not talk.queue.is_empty


def test_a_follow_up_being_spoken_answers_a_refused_reply() -> None:
    talk = _Talk()
    talk.queue.ask_follow_up("weather")
    talk.queue.drop_waiting()
    talk.queue.response_created(in_band=False)
    assert not talk.queue.is_follow_up_live
    talk.queue.response_created(in_band=True)
    assert talk.queue.is_follow_up_live

    assert talk.queue.ask_after_refusal()
    assert talk.queue.is_empty
    talk.queue.in_band_done()
    assert not talk.queue.is_follow_up_live


# --- a reply cut by an empty turn --------------------------------------------------------------


@pytest.mark.parametrize("answer", ["nothing", "words", "a response", "a new session"])
def test_a_cut_reply_is_asked_for_again_only_after_an_empty_turn(answer: str) -> None:
    queue = _Talk().queue
    queue.speech_started("i1", is_reply_cut=True)
    if answer == "words":
        queue.transcript_came()
    elif answer == "a response":
        queue.response_created(in_band=True)
    elif answer == "a new session":
        queue.session_opened()

    queue.ask_for_cut_reply()
    queue.ask_for_cut_reply()

    assert queue.drop_waiting() == (1 if answer == "nothing" else 0)


# --- speaking first, and a session's end -------------------------------------------------------


def test_a_reply_after_a_note_is_asked_only_while_nothing_else_speaks() -> None:
    talk = _Talk()
    assert not talk.queue.ask_unless_busy(is_user_speaking=True)
    assert talk.queue.ask_unless_busy(is_user_speaking=False)
    assert not talk.queue.ask_unless_busy(is_user_speaking=False)  # one is waiting
    talk.queue.drop_waiting()

    talk.begin()
    assert not talk.queue.ask_unless_busy(is_user_speaking=False)
    assert talk.queue.is_empty


@in_instant_time
async def test_a_new_session_owes_nothing_of_the_last() -> None:
    talk = _Talk()
    talk.start()
    talk.queue.ask()
    await asyncio.sleep(REPLY_SECONDS * 2)
    talk.queue.speech_started("i1", is_reply_cut=False)
    talk.queue.owe_output("stale")
    talk.queue.ask_follow_up("weather")
    talk.queue.ask({ANNOUNCEMENT: "Tea is ready."})

    assert talk.queue.session_opened() == 2

    assert talk.queue.creates_sent == 0
    assert talk.queue.open_turn is None
    assert not talk.queue.ask_after_refusal()
    talk.queue.ask()
    await settle()
    assert talk.wire.creates() == [{}, {}]
