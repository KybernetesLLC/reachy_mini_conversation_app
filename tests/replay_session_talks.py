"""The scripted talks about the session itself, and what is put into or taken from the talk.

They go beside those of `replay_talks.py`: the connection as it opens, drops and closes, tool
results, notes, thoughts, pictures, and how full his context is.
"""

from __future__ import annotations

import asyncio
import tempfile

from reachy_companion.base.told_part import Part
from websockets.exceptions import ConnectionClosedError

from reply_replay import Fields, ServiceEvent, Talk, glance, now_seconds, send_frame

SPEECH_DELTAS = 90  # one a second: longer than any limit on a person's turn
TURNS_THAT_FILL_THE_TALK = 13


async def _try_every_way_in(talk: Talk) -> None:
    """Do all that can reach the service from outside, whether or not it can be reached."""
    handler = talk.handler
    for way_in in (
        lambda: handler.say("The bread is ready."),
        lambda: handler.type_text("Typed words."),
        lambda: handler.add_note("Sam has come in.", now=True),
        lambda: handler.answer_thought("t1", "Sam", "Hello.", [], []),
    ):
        try:
            await way_in()
        except RuntimeError as error:
            talk.recording.add("refused", str(error))
    talk.recording.add("connected", handler.is_connected())
    await handler.cancel_response()
    await send_frame(talk, 1, 2, 3)
    await glance(talk)


async def refused_connection(talk: Talk) -> None:
    """The service refuses a connection, then the first write to it fails, then it takes one."""
    await talk.lose_session()
    talk.refusal = OSError("refused")
    await talk.open_session()
    talk.send_seconds = 0.5
    talk.begin_session()
    await talk.wait(0.2)
    talk.connection.is_lost = True
    await talk.wait(1)
    talk.send_seconds = None
    await talk.open_session()
    await talk.person_says("u1", "Hello?")
    await talk.reply("r1", "Hello.")


async def first_write_is_slow(talk: Talk) -> None:
    """Nothing reaches the service before his instructions do."""
    await talk.lose_session()
    talk.send_seconds = 0.5
    talk.begin_session()
    await talk.wait(0.2)
    await _try_every_way_in(talk)
    await talk.wait(0.5)
    talk.connection.send_seconds = None
    await _try_every_way_in(talk)
    await talk.wait(1)


async def closed_while_connecting(talk: Talk) -> None:
    """The console closes the session at each wait of the connect."""
    await talk.close_session()
    talk.build_seconds, talk.open_seconds, talk.send_seconds = 0.5, 0.5, 0.5
    for seconds in (0.2, 0.7, 1.2):  # as the client is built, in the connect, in the first write
        talk.begin_session()
        await talk.wait(seconds)
        await talk.close_session()
        await talk.wait(2)
        await talk.close_session()
        await talk.wait(2)


async def closed_with_everything_waiting(talk: Talk) -> None:
    """A goodbye: a tool runs, a note and a thought wait, he is speaking, and the session closes."""
    await talk.person_says("u1", "Goodbye.")
    await talk.handler.answer_thought("t1", "Sam", "Hello.", [], [])
    await talk.reply_starts("r1")
    await talk.reply_words("r1", "Goodbye! ")
    await talk.reply_sounds("r1", 1)
    await talk.tool_call("r1", "weather", "c1")
    talk.handler.add_note("Sam has gone out.")
    await talk.handler.say("The bread is ready.")
    await talk.person_starts("u2")
    await talk.close_session()
    await _try_every_way_in(talk)
    await talk.open_session()
    await talk.wait(3)
    await talk.close_session()


async def closed_with_a_send_waiting(talk: Talk) -> None:
    """The session closes while each kind of send is under way."""
    await talk.wait(3)
    for send in (
        lambda: talk.handler.type_text("Typed words."),
        lambda: glance(talk),
        lambda: send_frame(talk, 1, 2),
        lambda: talk.handler.add_note("Sam has come in.", now=True),
    ):
        talk.connection.send_seconds = 0.3
        sending = asyncio.ensure_future(send())
        await talk.wait(0.1)
        await talk.close_session()
        [outcome] = await asyncio.gather(sending, return_exceptions=True)
        talk.recording.add("send ended", type(outcome).__name__)
        await talk.open_session()


async def closed_without_a_frame(talk: Talk) -> None:
    """The service never answers our close: it is still our close, and no failure."""
    await talk.person_says("u1", "Goodbye.")
    talk.connection.answers_close = False
    await talk.close_session()
    await talk.open_session()


async def event_that_fails(talk: Talk) -> None:
    """The handling of an event raises with the connection open: it is left, and he is back."""
    await talk.person_says("u1", "Is it windy?")
    await talk.reply_starts("r1")
    await talk.reply_sounds("r1", 1)
    await talk.tool_call("r1", "weather", "c1")
    talk.listening_fails = True
    await talk.person_starts("u2")
    talk.listening_fails = False
    await _try_every_way_in(talk)
    await talk.open_session()
    await talk.wait(3)


async def drop_found_by_a_tool(talk: Talk) -> None:
    """A tool's send finds the connection gone; a second result comes before the drop is seen."""
    await talk.person_says("u1", "Is it windy, and is it high tide?")
    await talk.reply_starts("r1")
    await talk.tool_call("r1", "tide_times", "c1")
    await talk.tool_call("r1", "broken_tool", "c2")
    await talk.tool_call("r1", "weather", "c3")
    await talk.reply_ends("r1")
    talk.connection.is_lost = True
    await talk.wait(2)
    await _try_every_way_in(talk)
    await talk.lose_session()
    await talk.open_session()
    await talk.person_says("u2", "And now?")
    await talk.reply_starts("r2")
    await talk.tool_call("r2", "tide_times", "c4")
    await talk.reply_ends("r2")
    await talk.wait(1)


async def picture_with_slow_sends(talk: Talk) -> None:
    """A camera's picture goes after its result and before the follow-up, then the report."""
    await talk.person_says("u1", "What is on the table?")
    await talk.reply_starts("r1")
    await talk.tool_call("r1", "camera", "c1", '{"question": "what is there?"}')
    await talk.reply_ends("r1")
    talk.connection.send_seconds = 0.2
    await talk.wait(2)
    await talk.reply("r2", "A cup.")
    await talk.person_says("u2", "And now?")
    await talk.reply_starts("r3")
    await talk.tool_call("r3", "camera", "c2")
    await talk.reply_ends("r3")
    await talk.wait(0.6)  # between the result and the picture
    talk.connection.is_lost = True
    await talk.wait(1)


async def answer_after_its_reply_is_lost(talk: Talk) -> None:
    """A reply's end never comes: its tool's answer is held to the limit, then not sent."""
    await talk.person_says("u1", "Is it high tide?")
    await talk.reply_starts("r1")
    await talk.tool_call("r1", "tide_times", "c1")
    await talk.wait(31)
    await talk.reply_starts("r2")
    await talk.tool_call("r2", "stay_quiet", "c2")
    await talk.reply_ends("r2")
    await talk.wait(1)
    await talk.reply_starts("r3")
    await talk.tool_call("r3", "tide_times", "c3")
    await talk.reply_ends("r3")
    await talk.wait(40)
    await talk.reply("r4", "At noon.")


async def tools_across_a_turn(talk: Talk) -> None:
    """Two tools of one reply end on either side of a person's next words: one follow-up."""
    await talk.person_says("u1", "Is it windy, and is it high tide?")
    await talk.reply_starts("r1")
    await talk.reply_words("r1", "Let me see.")
    await talk.tool_call("r1", "tide_times", "c1")
    await talk.tool_call("r1", "express", "c2")
    await talk.tool_call("r1", "weather", "c3")
    await talk.reply_ends("r1")
    await talk.wait(0.3)
    await talk.person_says("u2", "Take your time.")
    await talk.reply("r2", "I will.")
    await talk.wait(3)


async def glances(talk: Talk) -> None:
    """A picture is added at the open, in speech, in a reply, and as its session goes."""
    await glance(talk, at_open=True)
    await talk.person_starts("u1")
    await glance(talk, picture_seconds=1.0)
    await talk.person_said("u1", "Hello.")
    await talk.reply_starts("r1")
    await glance(talk)
    await talk.reply_ends("r1")
    await talk.person_says("u2", "And you?")
    await talk.reply("r2", "Well.")
    taking = asyncio.create_task(glance(talk, picture_seconds=1.0))
    await talk.lose_session()
    await taking
    await talk.open_session()
    taking = asyncio.create_task(glance(talk, picture_seconds=1.5))
    await talk.close_session()
    await talk.open_session()
    await taking
    await talk.person_says("u3", "Hello again.")
    await talk.reply("r3", "Hello.")
    await glance(talk, at_open=True)


async def notes_in_every_state(talk: Talk) -> None:
    """Notes wait for quiet, to their limit, through a cut-in, and never cross a session."""
    handler = talk.handler
    handler.add_note("Sam has come in [quietly].", item_id="note_1")
    await talk.person_says("u1", "Hello.")
    await talk.wait(1.9)
    await talk.reply_starts("r1")  # as the note's quiet begins
    talk.recording.add("note now", await handler.add_note("Sam sat down.", now=True))
    talk.recording.add("why", handler.note_drop_reason)
    await talk.wait(1)
    await talk.reply_ends("r1")
    await talk.wait(3)
    await talk.person_starts("u2")
    talk.recording.add("note now", await handler.add_note("Sam spoke.", now=True))
    handler.add_note("Ann is no longer in view.")
    await talk.wait(31)
    await talk.person_said("u2", "")
    await handler.say("The bread is ready.")
    talk.recording.add("note now", await handler.add_note("Sam left.", now=True))
    await talk.refused("server_error", "try again")
    await talk.wait(31)
    talk.connection.is_lost = True
    talk.recording.add("note now", await handler.add_note("Sam is back.", now=True))
    talk.recording.add("why", handler.note_drop_reason)
    talk.connection.is_lost = False
    handler.add_note("Kept for this session only.")
    await talk.lose_session()
    await talk.open_session()
    handler.add_note("Lost with this session.")
    await talk.close_session()
    await talk.wait(5)


async def thoughts(talk: Talk) -> None:
    """Thoughts: one given twice, with pictures, leaked, empty, failed, and lost with a session."""
    handler = talk.handler
    tag = {"companion": "thought", "thought": "t1"}
    with tempfile.NamedTemporaryFile(suffix=".png") as picture:
        picture.write(b"picture")
        picture.flush()
        pictures = [picture.name, "/no/such/picture.jpg"]
        room = [("Ann", "Hi."), ("him", "Hello.")]
        await handler.answer_thought("t1", "Sam", "Are the plants dry?", pictures, room)
        await handler.answer_thought("t1", "Sam", "Are the plants dry?", pictures, room)
    await talk.reply_starts("w1", tag)
    await talk.hear("response.output_text.done", response_id="w1", text="")
    await talk.reply_ends("w1", metadata=tag, text="<speak>They are fine.</speak>")
    await talk.reply_ends("w1", metadata=tag, text="Again.")
    for text, status in (("<stay_quiet/>", "completed"), ("", "completed"), ("No.", "failed")):
        await handler.answer_thought("t1", "Sam", "", [], [])
        await talk.reply_starts("w2", tag)
        await talk.reply_ends("w2", metadata=tag, text=text, status=status)
    await handler.answer_thought("t2", "Sam", "Hello.", [], [])
    await talk.lose_session()
    await talk.open_session()
    await handler.answer_thought("t2", "Sam", "Hello.", [], [])
    await talk.wait(1)


def _block(talk: Talk, version: int, through: str) -> Fields:
    """Return the parts the companion sends after a drop or a trim: a block cut at an item."""
    block = Part(
        name="block",
        version=version,
        session=talk.handler.memory_read_at,
        value={"text": f"Earlier: talk {version}.", "through": through, "top": version},
        expires_at=None,
    )
    return Fields(held={"block": block})


async def full_talk(talk: Talk) -> None:
    """The talk fills up: a trim after a transcript, its deletes in a reply, a trim in a reply."""
    for turn in range(1, TURNS_THAT_FILL_THE_TALK + 1):
        await talk.person_says(f"u{turn}", "Go on.")
        await talk.reply(f"r{turn}", "And then.", tokens=2000 + 300 * turn)
    await talk.reply_starts("r20")
    talk.handler.parts_changed(_block(talk, 1, "u10"))
    await talk.settle()
    await talk.reply_ends("r20", tokens=6000)
    await talk.reply("r21", "And then.", tokens=2300)
    await talk.reply("r22", "And then.", tokens=2400)
    await talk.reply_starts("r23")
    for turn in range(20, 32):
        await talk.hear("conversation.item.created", item=Fields(id=f"u{turn}", role="user"))
        await talk.hear(
            "conversation.item.input_audio_transcription.completed",
            item_id=f"u{turn}",
            transcript="Go on.",
        )
    await talk.reply_ends("r23", tokens=2500)
    await talk.wait(31)
    await talk.person_says("u40", "Go on.")


async def dropped_context(talk: Talk) -> None:
    """The service drops the talk: his input falls, and it is measured afresh."""
    await talk.person_says("u1", "Tell me a story.")
    await talk.reply("r1", "Once there was a boat.", tokens=2000)
    await talk.person_says("u2", "Go on.")
    await talk.reply("r2", "It was blue.", tokens=9000)
    await talk.person_says("u3", "Go on.")
    await talk.reply("r3", "It sailed.", tokens=2100)
    talk.handler.parts_changed(_block(talk, 1, "u3"))
    await talk.settle()
    await talk.reply("r4", "Far away.", tokens=9000)
    await talk.reply_starts("f1", {"companion": "filler"})
    await talk.reply_ends("f1", metadata={"companion": "filler"}, tokens=100)
    await talk.reply("r5", "The end.", tokens=None)
    await talk.reply("r6", "The end.", tokens=None)
    talk.handler.want_instructions("a session opened on a live connection")
    await talk.reply("r7", "Again?", tokens=9100)
    await talk.reply("r8", "No?", tokens=9100)


async def long_speech(talk: Talk) -> None:
    """A person speaks for a minute and a half, and only their unfinished words arrive."""
    await talk.person_starts("u1")
    for _ in range(SPEECH_DELTAS):
        await talk.hear(
            "conversation.item.input_audio_transcription.delta", item_id="u1", delta="and "
        )
        await talk.wait(1)
    await talk.person_said("u1", "And that was it.")
    await talk.reply("r1", "What a day.")


async def speech_after_an_interrupt(talk: Talk) -> None:
    """The supervisor stops his reply, and the person who spoke over it speaks on."""
    await talk.person_says("u1", "Tell me a story.")
    await talk.reply_starts("r1")
    await talk.reply_sounds("r1", 1)
    await talk.person_starts("u2")
    await talk.handler.cancel_response()
    await talk.reply_sounds("r1", 2)
    for _ in range(5):
        await talk.hear(
            "conversation.item.input_audio_transcription.delta", item_id="u2", delta="no "
        )
        await talk.reply_sounds("r1", 2)
    await talk.reply_ends("r1", status="cancelled", reason="turn_detected")
    await talk.person_said("u2", "No, a shorter one.")
    await talk.reply("r2", "There was a boat.")


async def heard_replies(talk: Talk) -> None:
    """The speaker's monitor hears replies: the newest, one from before a drop, and none."""
    handler = talk.handler
    await talk.person_says("u1", "Hello.")
    started = now_seconds()
    await talk.reply("r1", "Hello.")
    handler.mark_reply_heard(now_seconds(), now_seconds() + 0.4)
    handler.mark_reply_heard(now_seconds(), now_seconds() + 0.4)
    await talk.reply("r2", "How are you?")
    await talk.lose_session()
    handler.mark_reply_heard(started, started)
    await talk.open_session()
    handler.mark_reply_heard(now_seconds(), now_seconds() + 0.2)
    for reply in range(3, 13):
        await talk.reply(f"r{reply}", "And?")
    handler.mark_reply_heard(started, started + 1)
    handler.mark_reply_heard(now_seconds(), now_seconds() + 31)
    await talk.reply("r13", "And?")
    await talk.reply("r14", "So?")
    handler.mark_reply_heard(now_seconds(), now_seconds() + 1)


async def microphone_frames(talk: Talk) -> None:
    """Frames of each shape, on a connection that is open, failing, gone and new."""
    await send_frame(talk, 1, 2, 3)
    await send_frame(talk, 1, 2, 3, channels=2)
    await send_frame(talk)
    talk.connection.is_lost = True
    await send_frame(talk, 4)
    await talk.lose_session()
    await send_frame(talk, 5)
    await talk.open_session()
    await send_frame(talk, 6)


async def the_talks_items(talk: Talk) -> None:
    """Items of the talk arrive, his own and the tail's, and turns that end with no item."""
    await talk.person_says("u1", "Hello.")
    for kind in ("conversation.item.created", "conversation.item.added"):
        await talk.hear(kind, item=Fields(id="said_1", type="message", role="assistant"))
    tail = Fields(id="tail_unknown", type="message", role="system")
    await talk.hear("conversation.item.created", item=tail)
    await talk.hear("conversation.item.deleted", item_id="tail_unknown")
    await talk.hear("response.output_item.added", item=None)
    await talk.hear("response.output_audio.done", response_id="r1")
    await talk.hear("rate_limits.updated")
    talk.connection.feed(ServiceEvent("input_audio_buffer.speech_started", item_id=None))
    await talk.hear(
        "conversation.item.input_audio_transcription.completed", item_id=None, transcript="Yes."
    )
    await talk.person_starts("u3")
    await talk.hear(
        "conversation.item.input_audio_transcription.completed", item_id="u3", transcript=None
    )
    await talk.person_starts("u4")
    await talk.hear("conversation.item.input_audio_transcription.failed", item_id="u4")


async def reported_errors(talk: Talk) -> None:
    """Errors the page shows, and those it does not."""
    for code in ("server_error", "input_audio_buffer_commit_empty", "response_cancel_not_active"):
        await talk.refused(code, "try again")
    await talk.hear("error", error=None)
    talk.connection.feed(ConnectionClosedError(None, None))
    await talk.settle()


SESSION_TALKS = {
    script.__name__: script
    for script in (
        refused_connection,
        first_write_is_slow,
        closed_while_connecting,
        closed_with_everything_waiting,
        closed_with_a_send_waiting,
        closed_without_a_frame,
        event_that_fails,
        drop_found_by_a_tool,
        picture_with_slow_sends,
        answer_after_its_reply_is_lost,
        tools_across_a_turn,
        glances,
        notes_in_every_state,
        thoughts,
        full_talk,
        dropped_context,
        long_speech,
        speech_after_an_interrupt,
        heard_replies,
        microphone_frames,
        the_talks_items,
        reported_errors,
    )
}
