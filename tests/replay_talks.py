"""The scripted talks whose recordings a change to the speech handler must not change.

Each talk is made for one order of events that decides whether he speaks, stays silent or is cut.
`tests/data/reply_replay/` holds what the handler did in each; `test_reply_replay.py` compares.
"""

from __future__ import annotations

import asyncio

from reachy_companion.base.told_part import Part

from reply_replay import Fields, ServiceEvent, Talk, finished_response

PROMISE = "Let me look that up for you."
NUDGE = {"companion": "nudge"}
FILLER = {"companion": "filler"}
OWED = "Cannot create a response while function call outputs are pending"
ACTIVE = "conversation_already_has_active_response"


async def plain_turns(talk: Talk) -> None:
    """Two turns, a reply to each, and a wait long enough for a hold to run out."""
    await talk.person_says("u1", "What colour is the sea?")
    await talk.reply("r1", "It is blue today, I think.")
    await talk.wait(4)
    await talk.person_says("u2", "And the sky?")
    await talk.reply_starts("r2")
    await talk.reply_sounds("r2", 1)
    await talk.wait(0.4)
    await talk.reply_sounds("r2", 2)
    await talk.reply_transcript("r2", "Also blue.")
    await talk.reply_ends("r2")


async def cut_in(talk: Talk) -> None:
    """A person speaks over his reply; a second time it is a noise, and he goes on."""
    await talk.person_says("u1", "Tell me a story.")
    await talk.reply_starts("r1")
    await talk.reply_words("r1", "Once there was a boat ")
    await talk.reply_sounds("r1", 1)
    talk.unplayed = (6.0, 4.0)
    await talk.person_starts("u2")
    await talk.reply_sounds("r1", 2)
    await talk.reply_ends("r1", status="cancelled", reason="turn_detected")
    await talk.person_said("u2", "A shorter one.")
    await talk.reply_starts("r2")
    await talk.reply_sounds("r2", 1)
    await talk.person_starts("u3")
    await talk.reply_ends("r2", status="cancelled", reason="turn_detected")
    await talk.person_said("u3", "")
    await talk.reply("r3", "So, the boat went home.")
    talk.unplayed = (6.0, 0.2)
    await talk.person_starts("u4")
    await talk.hear("conversation.item.input_audio_transcription.failed", item_id="u4")
    await talk.person_starts("u5")
    await talk.handler.end_user_turn()


async def cut_in_and_a_second_empty_end(talk: Talk) -> None:
    """A person's words cut his reply, then the same turn ends again, empty: one reply is due."""
    await talk.person_says("u1", "Tell me a story.")
    await talk.reply_starts("r1")
    await talk.reply_sounds("r1", 1)
    talk.unplayed = (6.0, 4.0)
    await talk.person_starts("u2")
    await talk.reply_ends("r1", status="cancelled", reason="turn_detected")
    await talk.person_said("u2", "A shorter one.")
    await talk.person_said("u2", "")
    await talk.reply("r2", "There was a boat.")
    await talk.wait(1)


async def refused_reply(talk: Talk) -> None:
    """His reply is refused: while a tool's output is owed, twice, then with none owed."""
    await talk.person_says("u1", "Smile and tell me the weather.")
    await talk.reply_starts("r1")
    await talk.tool_call("r1", "weather", "c1")
    await talk.reply_ends("r1")
    await talk.person_says("u2", "Are you there?")
    await talk.refused("invalid_request_error", OWED)
    await talk.refused("invalid_request_error", OWED)
    await talk.wait(2)
    await talk.reply("r2", "It is clear outside.")
    await talk.wait(1)
    await talk.person_says("u3", "Thank you.")
    await talk.refused("invalid_request_error", OWED)
    await talk.handler.say("The timer is done.")
    for _ in range(6):
        await talk.refused(ACTIVE, "active")
        await talk.wait(0.6)


async def leaked_call(talk: Talk) -> None:
    """A reply holds a tool call as text: cut before a sound, after one, and only logged."""
    await talk.person_says("u1", "Be quiet for a while.")
    await talk.reply_starts("r1")
    await talk.reply_sounds("r1", 1)
    await talk.reply_words("r1", "<stay_quiet/>")
    await talk.wait(0.5)
    await talk.reply_sounds("r1", 2)
    await talk.reply_transcript("r1", "<stay_quiet/>")
    await talk.reply_ends("r1")
    await talk.person_says("u2", "Are you happy?")
    await talk.reply_starts("r2")
    await talk.reply_sounds("r2", 1)
    await talk.wait(0.4)
    await talk.reply_transcript("r2", '<tool_code>express(feeling="joy")</tool_code>')
    await talk.reply_ends("r2")
    await talk.person_says("u3", "Really?")
    text = 'Sure I am. express(feeling="joy")'
    await talk.reply("r3", text)
    await talk.person_says("u4", "Dance!")
    await talk.reply("r4", "Dance!")
    await talk.reply("r5", "<speak>Yes.</speak>")
    await talk.reply("r6", "Well <blink> yes.")
    await talk.reply_starts("r7")
    await talk.reply_words("r7", "Sure. <tool_code> express(")
    await talk.reply_ends("r7", status="cancelled")
    await talk.wait(1)


async def gesture_in_a_cut_reply(talk: Talk) -> None:
    """A reply is cut, so nobody hears it: the gesture it called for gets a reply after all."""
    await talk.person_says("u1", "Are you happy?")
    await talk.reply_starts("r1")
    await talk.reply_words("r1", "(smiles)")
    await talk.reply_transcript("r1", "(smiles)")
    await talk.tool_call("r1", "express", "c1")
    await talk.reply_ends("r1")
    await talk.wait(1)
    await talk.reply("r2", "Yes, I am.")


async def missed_call(talk: Talk) -> None:
    """He promises to find something out and calls nothing: one nudge a turn, held for a turn."""
    await talk.person_says("u1", "Who won the race?")
    await talk.reply("r1", PROMISE)
    await talk.reply_starts("r2", NUDGE)
    await talk.reply_words("r2", PROMISE)
    await talk.reply_ends("r2", metadata=NUDGE)
    await talk.wait(1)
    await talk.person_says("u2", "Well?")
    await talk.reply_starts("r3")
    await talk.reply_transcript("r3", PROMISE)
    await talk.handler.cancel_response()
    await talk.reply_ends("r3", status="cancelled")
    await talk.wait(1)


async def missed_calls_in_two_turns(talk: Talk) -> None:
    """A missed call, a promise that is kept, and another missed call: each turn has its nudge."""
    await talk.person_says("u1", "Who won the race?")
    await talk.reply("r1", PROMISE)
    await talk.reply("r2", "It was a draw.", metadata=NUDGE)
    await talk.person_says("u2", "And the one before?")
    await talk.reply_starts("r3")
    await talk.reply_transcript("r3", PROMISE)
    await talk.tool_call("r3", "web_search", "c1", '{"query": "race"}')
    await talk.reply_ends("r3")
    await talk.wait(4)
    await talk.reply("r4", "Blue won.")
    await talk.person_says("u3", "And the first?")
    await talk.reply("r5", PROMISE)
    await talk.wait(1)


async def slow_search(talk: Talk) -> None:
    """A search runs: a filler, the answer's follow-up, and an announcement behind both."""
    await talk.person_says("u1", "What colour is a ruby?")
    await talk.reply_starts("r1")
    await talk.tool_call("r1", "web_search", "c1", '{"query": "ruby"}')
    await talk.reply_ends("r1")
    await talk.reply_starts("f1", FILLER)
    await talk.reply_sounds("f1", 1)
    await talk.reply_transcript("f1", "One moment.")
    await talk.reply_ends("f1", metadata=FILLER)
    await talk.handler.say("The bread is ready.")
    await talk.wait(4)
    await talk.reply("r2", "A ruby is red.")
    await talk.wait(0.1)
    await talk.reply("r3", "By the way, the bread is ready.")


async def tool_batches(talk: Talk) -> None:
    """Tools of every kind: together, failing, only gesturing, and called with nothing readable."""
    await talk.person_says("u1", "Show me the room and the weather.")
    await talk.reply_starts("r1")
    await talk.tool_call("r1", "camera", "c1", '{"question": "what is there?"}')
    await talk.tool_call("r1", "weather", "c2")
    await talk.tool_call("r1", "broken_tool", "c3")
    await talk.reply_ends("r1")
    await talk.wait(1.1)
    await talk.reply_starts("f1", FILLER)
    await talk.reply_ends("f1", metadata=FILLER)
    await talk.wait(2)
    await talk.reply("r2", "A table, and it is clear.")
    await talk.person_says("u2", "Nice.")
    await talk.reply_starts("r3")
    await talk.reply_words("r3", "Thank you!")
    await talk.tool_call("r3", "express", "c4")
    await talk.wait(1)
    await talk.reply_ends("r3")
    await talk.wait(1)
    await talk.reply_starts("r4")
    await talk.tool_call("r4", "stay_quiet", "c5")
    await talk.hear("response.function_call_arguments.done", response_id="r4", name=None)
    await talk.reply_ends("r4")
    await talk.reply_starts("r5")
    await talk.tool_call("r5", "dance", "c6", "not json")
    await talk.handler.cancel_response()
    await talk.reply_ends("r5", status="cancelled")
    await talk.wait(1)


async def _follow_up_due_in_a_newer_turn(talk: Talk) -> None:
    """A tool's answer comes while the person has begun to speak again."""
    await talk.person_says("u1", "Is it windy?")
    await talk.reply_starts("r1")
    await talk.tool_call("r1", "tide_times", "c1")
    await talk.reply_ends("r1")
    await talk.person_starts("u2")
    await talk.wait(0.5)


async def follow_up_and_a_turn_that_is_answered(talk: Talk) -> None:
    """The newer turn's reply carries the tool's answer, so the follow-up is dropped."""
    await _follow_up_due_in_a_newer_turn(talk)
    await talk.person_said("u2", "I mean, right now.")
    await talk.reply("r2", "It is calm.")
    await talk.wait(1)


async def follow_up_and_an_empty_turn(talk: Talk) -> None:
    """The newer turn is empty, so the follow-up goes."""
    await _follow_up_due_in_a_newer_turn(talk)
    await talk.person_said("u2", "")
    await talk.reply("r2", "It is calm.")
    await talk.wait(1)


async def follow_up_and_a_turn_without_end(talk: Talk) -> None:
    """The newer turn's end never comes, so the follow-up goes at its limit."""
    await _follow_up_due_in_a_newer_turn(talk)
    await talk.wait(35)
    await talk.reply("r2", "It is calm.")
    await talk.wait(1)


async def follow_up_and_a_failed_turn(talk: Talk) -> None:
    """The newer turn's transcription fails, so the follow-up goes at once."""
    await _follow_up_due_in_a_newer_turn(talk)
    await talk.hear("conversation.item.input_audio_transcription.failed", item_id="u2")
    await talk.wait(1)
    await talk.reply("r2", "It is calm.")
    await talk.wait(1)


async def follow_up_due_as_a_turn_begins(talk: Talk) -> None:
    """A tool's answer comes while the new turn's tail is being sent: the follow-up is held."""
    await talk.person_says("u1", "Is it windy?")
    await talk.reply_starts("r1")
    await talk.tool_call("r1", "tide_times", "c1")
    await talk.reply_ends("r1")
    talk.connection.send_seconds = 0.3
    await talk.wait(0.4)
    await talk.person_starts("u2")
    await talk.wait(3)
    await talk.person_said("u2", "I mean, right now.")
    await talk.reply("r2", "It is calm.")
    await talk.wait(1)


async def _nudge_due_in_a_newer_turn(talk: Talk) -> None:
    """His missed call ends as the person speaks again, and a part of his context changes."""
    await talk.person_says("u1", "Who won the race?")
    await talk.reply_starts("r1")
    await talk.reply_transcript("r1", PROMISE)
    talk.connection.feed(ServiceEvent("response.done", response=finished_response("r1")))
    talk.connection.feed(ServiceEvent("input_audio_buffer.speech_started", item_id="u2"))
    await talk.wait(1)
    now = Part(
        name="now",
        version=1,
        session=talk.handler.memory_read_at,
        value={"text": "The kettle is on.", "at_mono": 1003.0},
        expires_at=1200.0,
    )
    talk.handler.parts_changed(Fields(held={"now": now}))
    await talk.settle()


async def nudge_and_a_turn_that_is_answered(talk: Talk) -> None:
    """The nudge goes after the newer turn's reply."""
    await _nudge_due_in_a_newer_turn(talk)
    await talk.person_said("u2", "Never mind.")
    await talk.reply("r2", "As you like.")
    await talk.wait(1)
    await talk.reply("r3", "It was a draw.", metadata=NUDGE)


async def nudge_and_an_empty_turn(talk: Talk) -> None:
    """The nudge goes at the newer turn's empty end."""
    await _nudge_due_in_a_newer_turn(talk)
    await talk.person_said("u2", "")
    await talk.reply("r3", "It was a draw.", metadata=NUDGE)


async def nudge_and_a_turn_without_end(talk: Talk) -> None:
    """The nudge goes at its limit."""
    await _nudge_due_in_a_newer_turn(talk)
    await talk.wait(35)
    await talk.reply("r3", "It was a draw.", metadata=NUDGE)


async def lost_ends(talk: Talk) -> None:
    """Replies whose end never comes: ended by a newer reply, and at their own limit."""
    await talk.person_says("u1", "Hello.")
    await talk.reply_starts("r1")
    await talk.person_says("u2", "Hello?")
    await talk.reply_starts("r2")
    await talk.tool_call("r2", "tide_times", "c1")
    await talk.handler.type_text("Type to me.")
    await talk.wait(31)
    await talk.reply_starts("r3")
    await talk.wait(31)
    await talk.reply_ends("r2")
    await talk.reply_ends("r3")
    await talk.handler.say("Lunch is ready.")
    await talk.wait(31)


async def follow_up_whose_end_is_lost(talk: Talk) -> None:
    """A follow-up's end is lost: then an announcement, and a refused reply."""
    await talk.person_says("u1", "Is it high tide?")
    await talk.reply_starts("r1")
    await talk.tool_call("r1", "tide_times", "c1")
    await talk.reply_ends("r1")
    await talk.wait(0.5)
    await talk.reply_starts("r2")
    await talk.wait(31)
    await talk.reply_starts("r3")
    await talk.handler.say("The bath is full.")
    await talk.refused("invalid_request_error", OWED)
    await talk.reply_ends("r3")
    await talk.reply("r4", "The bath is full.")


async def interrupted(talk: Talk) -> None:
    """The supervisor stops his reply: its later sound is dropped, its tool gets no follow-up."""
    await talk.person_says("u1", "Is it high tide?")
    await talk.reply_starts("r1")
    await talk.reply_sounds("r1", 1)
    await talk.tool_call("r1", "tide_times", "c1")
    await talk.handler.cancel_response()
    await talk.reply_sounds("r1", 2)
    await talk.refused("response_cancel_not_active", "nothing to cancel")
    await talk.reply_ends("r1", status="cancelled")
    await talk.wait(1)
    await talk.handler.cancel_response()
    await talk.reply("r2", "High tide is at noon.")


async def announcement_as_a_reply_ends(talk: Talk) -> None:
    """His reply ends while an announcement's cancel is being sent: the cancel still goes first."""
    await talk.person_says("u1", "Hello.")
    await talk.reply_starts("r1")
    await talk.reply_sounds("r1", 1)
    talk.connection.send_seconds = 0.5
    announcing = asyncio.create_task(talk.handler.say("The bread is ready."))
    await talk.wait(0.1)
    await talk.reply_ends("r1")
    await announcing
    await talk.wait(3)
    await talk.reply("r2", "The bread is ready.")


async def lost_session(talk: Talk) -> None:
    """The connection drops in a reply, with a tool out and requests waiting; twice he is back."""
    await talk.person_says("u1", "Is it windy?")
    await talk.reply_starts("r1")
    await talk.reply_sounds("r1", 1)
    await talk.tool_call("r1", "weather", "c1")
    await talk.handler.say("The bread is ready.")
    await talk.handler.request_reply()
    await talk.lose_session()
    await talk.open_session()
    await talk.wait(3)
    await talk.person_starts("u2")
    await talk.person_said("u2", "")
    await talk.handler.request_reply()
    await talk.reply("r1", "Hello again.")
    await talk.handler.say("The bread is ready.")
    await talk.close_session()
    await talk.open_session()
    await talk.reply("r1", "Hello once more.")


async def written_reply(talk: Talk) -> None:
    """A thought from afar is answered in writing, once cut off by speech and once not sent."""
    tag = {"companion": "thought", "thought": "t1"}
    await talk.handler.answer_thought("t1", "Sam", "Are the plants dry?", [], [("Ann", "Hi.")])
    await talk.settle()
    await talk.reply_starts("w1", tag)
    await talk.handler.request_reply()
    await talk.person_starts("u1")
    await talk.reply_ends("w1", metadata=tag, status="cancelled", reason="turn_detected")
    await talk.person_said("u1", "Good morning.")
    await talk.reply("r1", "Good morning!")
    await talk.reply_starts("w2", tag)
    await talk.hear("response.output_text.delta", response_id="w2", delta="They are ")
    await talk.hear("response.output_text.done", response_id="w2", text="They are fine.")
    await talk.reply_ends("w2", metadata=tag, text="They are fine.")
    await talk.handler.answer_thought("t2", "Sam", "And the cat?", [], [])
    talk.connection.is_lost = True
    await talk.wait(31)


async def notes_and_requests(talk: Talk) -> None:
    """Notes and requests for a reply, at quiet moments and in the middle of a reply."""
    await talk.wait(3)
    await talk.handler.add_note("Sam has come in.", now=True)
    await talk.handler.request_reply()
    await talk.settle()
    await talk.handler.request_reply()
    await talk.reply_starts("r1")
    await talk.handler.add_note("Sam sat down.", now=True)
    talk.handler.add_note("Ann is no longer in view.")
    await talk.reply_ends("r1")
    await talk.wait(3)
    await talk.person_starts("u1")
    await talk.handler.request_reply()


TALKS = {
    script.__name__: script
    for script in (
        plain_turns,
        cut_in,
        cut_in_and_a_second_empty_end,
        refused_reply,
        leaked_call,
        gesture_in_a_cut_reply,
        missed_call,
        missed_calls_in_two_turns,
        slow_search,
        tool_batches,
        follow_up_and_a_turn_that_is_answered,
        follow_up_and_an_empty_turn,
        follow_up_and_a_turn_without_end,
        follow_up_and_a_failed_turn,
        follow_up_due_as_a_turn_begins,
        nudge_and_a_turn_that_is_answered,
        nudge_and_an_empty_turn,
        nudge_and_a_turn_without_end,
        lost_ends,
        follow_up_whose_end_is_lost,
        interrupted,
        announcement_as_a_reply_ends,
        lost_session,
        written_reply,
        notes_and_requests,
    )
}
