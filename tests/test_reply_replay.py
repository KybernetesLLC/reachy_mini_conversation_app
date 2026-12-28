"""What the speech handler does in each scripted talk is what its recording holds.

`REPLY_REPLAY_WRITE=1` writes the recordings again. A change to one is a change to what he does.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from random_talks import random_talk
from replay_session_talks import SESSION_TALKS
from replay_talks import TALKS
from reply_replay import play

ALL_TALKS = {**TALKS, **SESSION_TALKS}
RECORDINGS = Path(__file__).parent / "data" / "reply_replay"


@pytest.mark.parametrize("name", ALL_TALKS)
def test_a_talk_goes_as_it_was_recorded(name: str) -> None:
    lines = play(ALL_TALKS[name]).lines
    path = RECORDINGS / f"{name}.jsonl"
    if os.environ.get("REPLY_REPLAY_WRITE"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert lines == path.read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("seed", range(20))
def test_a_random_talk_is_the_same_each_time_it_is_played(seed: int) -> None:
    first, second = (random_talk(seed).lines for _ in range(2))
    assert first == second
