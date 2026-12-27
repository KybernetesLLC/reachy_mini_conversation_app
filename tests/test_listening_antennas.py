"""His antennas while he listens: they stand still, and quick changes end on the last one."""

from __future__ import annotations

import pytest

from movement_support import FixedClock
from reachy_mini_conversation_app.movement.listening_antennas import (
    DEBOUNCE_SECONDS,
    EASE_BACK_SECONDS,
    ListeningAntennas,
)

SENT = (0.05, -0.05)
WANTED = (0.3, -0.3)


def _settled() -> tuple[ListeningAntennas, FixedClock]:
    """Return antennas whose last change is long past, with their clock."""
    clock = FixedClock()
    antennas = ListeningAntennas((0.0, 0.0), clock)
    clock.now += 1.0
    return antennas, clock


def test_a_listening_change_inside_the_debounce_is_deferred_not_dropped() -> None:
    antennas, clock = _settled()
    assert antennas.ask(listening=True, sent=SENT)
    assert not antennas.ask(listening=False, sent=SENT)
    assert antennas.is_listening

    assert not antennas.apply_deferred(SENT)
    clock.now += DEBOUNCE_SECONDS + 0.01

    assert antennas.apply_deferred(SENT)
    assert not antennas.is_listening
    assert not antennas.apply_deferred(SENT)


def test_a_later_change_replaces_a_deferred_one() -> None:
    clock = FixedClock()
    antennas = ListeningAntennas((0.0, 0.0), clock)  # so new that every change waits
    antennas.ask(listening=True, sent=SENT)
    antennas.ask(listening=False, sent=SENT)
    clock.now += DEBOUNCE_SECONDS + 0.01

    assert not antennas.apply_deferred(SENT)
    assert not antennas.is_listening


@pytest.mark.parametrize("sequence", [(False, True, False), (True, False, True)])
def test_the_last_listening_request_wins_through_the_public_api(
    sequence: tuple[bool, bool, bool],
) -> None:
    antennas, clock = _settled()
    for listening in sequence:
        antennas.ask(listening=listening, sent=SENT)
        antennas.apply_deferred(SENT)
    clock.now += DEBOUNCE_SECONDS + 0.01
    antennas.apply_deferred(SENT)

    assert antennas.is_listening is sequence[-1]


def test_the_antennas_stand_still_while_he_listens_and_ease_back_after() -> None:
    antennas, clock = _settled()
    antennas.ask(listening=True, sent=SENT)
    clock.now += 1.0
    assert antennas.antennas_to_send(WANTED) == SENT

    antennas.ask(listening=False, sent=SENT)
    clock.now += EASE_BACK_SECONDS / 2
    assert antennas.antennas_to_send(WANTED) == pytest.approx((0.175, -0.175))
    clock.now += EASE_BACK_SECONDS
    assert antennas.antennas_to_send(WANTED) == WANTED
