"""Parts, and views of a session, as the tests of what he is told need them."""

from __future__ import annotations

from dataclasses import replace

from reachy_mini_conversation_app.told_parts import Block, Part, View

SESSION = 5.0
S1 = {"version": 10.0, "row": 2, "up_to": 1000.0, "text": "Alli asked about ferries.", "cut": "u2"}
S2 = {"version": 20.0, "row": 4, "up_to": 2000.0, "text": "Then about the bus.", "cut": "u3"}
HI = "(a thought from Alli, answered) hi / (your reply) hello"
ACT = "If she answers, react to it first."
MEMORY = "- Ada keeps bees (Matt told you, 2026-11-02)"
NOTE = "Look it up. " * 13  # as long as a note for one response may be: 156 characters


def part(
    name: str,
    version: int,
    value: object,
    session: float | None = SESSION,
    expires_at: float | None = None,
) -> Part:
    return Part(name, version, value, session, expires_at)


def block_part(
    version: int,
    text: str,
    *,
    s: dict | None = None,
    top: int = 1,
    through: str | None = None,
    catch_up: int | None = None,
) -> Part:
    value = {"text": text, "top": top, "through": through, "s": s, "catch_up": catch_up}
    return part("block", version, value)


def line_part(version: int, item: str, expires_at: float | None = None) -> Part:
    value = {"item": item, "call": 1, "text": ACT}
    return part("line", version, value, session=None, expires_at=expires_at)


def now_part(version: int, expires_at: float | None = None, **fields: object) -> Part:
    value = {
        "time": "It's noon.",
        "here": [],
        "speaker": None,
        "lines": [],
        "agenda": None,
        "at_mono": 4.0,
        **fields,
    }
    return part("now", version, value, session=None, expires_at=expires_at)


def view_with(**fields: object) -> View:
    block = Block("## Your memory\nturns", 3, None, None, 1, 0.0)
    return replace(View("BASE", SESSION, block, S1, 0.0), **fields)
