"""Tests of the tool that tells the time."""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo, available_timezones

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reachy_mini_conversation_app.tools import (
    pollen_robotics_reachy_mini_time_tool__get_time as get_time,
)
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies

MOMENT = datetime(2026, 7, 1, 12, tzinfo=UTC)
HOUSEHOLD_ZONE = ZoneInfo("America/New_York")
ZONE_NAMES = st.sampled_from(sorted(available_timezones()))
# A case-insensitive disk also finds "utc", so any casing of a real name is left out.
KNOWN_NAMES = {name.lower() for name in available_timezones()}
MOMENTS = st.datetimes(datetime(2000, 1, 1), datetime(2037, 1, 1), timezones=st.just(UTC))


def _tell(
    timezone_name: str = "", compare_name: str = "", moment: datetime = MOMENT
) -> dict[str, Any]:
    return get_time.tell_time(
        moment,
        timezone_name=timezone_name,
        compare_name=compare_name,
        household_zone=HOUSEHOLD_ZONE,
    )


def _call(**arguments: object) -> dict[str, object]:
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    return asyncio.run(get_time.GetTime()(deps, **arguments))


@settings(deadline=None)
@given(moment=MOMENTS, name=ZONE_NAMES)
def test_any_timezone_gives_its_own_time_for_the_same_moment(moment: datetime, name: str) -> None:
    """The answer is the same moment, at that timezone's offset."""
    answer = _tell(name, moment=moment)

    told = datetime.fromisoformat(answer["iso"])
    assert abs(told - moment) < timedelta(seconds=1)
    assert told.utcoffset() == moment.astimezone(ZoneInfo(name)).utcoffset()
    assert answer["iso"].startswith(f"{answer['date']}T{answer['time']}")
    assert answer["timezone"] == name


@settings(deadline=None)
@given(moment=MOMENTS, first=ZONE_NAMES, second=ZONE_NAMES)
def test_the_difference_is_the_negative_of_the_reverse(
    moment: datetime, first: str, second: str
) -> None:
    """Swapping the two timezones changes only the sign."""
    forward = _tell(first, second, moment)
    back = _tell(second, first, moment)

    assert forward["time_difference_minutes"] == -back["time_difference_minutes"]
    assert forward["time_difference_hours"] == -back["time_difference_hours"]


@settings(deadline=None)
@given(
    name=st.text(min_size=1).filter(
        lambda text: text.strip() and text.strip().lower() not in KNOWN_NAMES
    )
)
def test_an_unknown_timezone_gives_an_error_in_words(name: str) -> None:
    """Any other text is an error answer from the tool, never an exception."""
    for answer in (_call(timezone=name), _call(compare_timezone=name)):
        assert list(answer) == ["error"]
        assert "unknown timezone" in str(answer["error"])


@pytest.mark.parametrize(
    "name", ["Mars/Olympus_Mons", "Canada", "../etc/passwd", "/etc/passwd", "a\0b", "x" * 5000]
)
def test_a_name_the_database_cannot_hold_gives_an_error_in_words(name: str) -> None:
    """Folders, paths, null bytes and long names are error answers too."""
    assert list(_call(timezone=name)) == ["error"]


def test_no_timezone_gives_the_households() -> None:
    """An empty name gives every field in the household's timezone."""
    answer = _tell()

    assert answer == {
        "iso": "2026-07-01T08:00:00-04:00",
        "date": "2026-07-01",
        "time": "08:00",
        "weekday": "Wednesday",
        "timezone": "America/New_York",
        "utc_offset_minutes": -240,
        "summary": "Wednesday, 01 July 2026, 08:00",
    }


def test_the_tool_uses_the_households_timezone_when_none_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call with no arguments is answered in the household's timezone."""
    monkeypatch.setattr(get_time, "HOUSEHOLD_ZONE", ZoneInfo("Asia/Tokyo"))

    assert _call()["timezone"] == "Asia/Tokyo"


def test_without_a_household_timezone_the_machines_own_is_used() -> None:
    """With no companion beside the app, the machine's timezone answers."""
    answer = get_time.tell_time(MOMENT, timezone_name="", compare_name="", household_zone=None)

    assert answer["iso"] == MOMENT.astimezone().isoformat(timespec="seconds")
    assert answer["timezone"] == MOMENT.astimezone().tzname()


@pytest.mark.parametrize(
    ("compare_name", "minutes", "summary"),
    [
        ("Asia/Kolkata", -210, "Asia/Kolkata is 3 hours 30 minutes behind Asia/Tokyo."),
        ("Australia/Brisbane", 60, "Australia/Brisbane is 1 hour ahead of Asia/Tokyo."),
        ("Asia/Seoul", 0, "Asia/Seoul has the same current UTC offset as Asia/Tokyo."),
    ],
)
def test_the_difference_is_said_in_words(compare_name: str, minutes: int, summary: str) -> None:
    """The summary gives hours, minutes and direction."""
    answer = _tell("Asia/Tokyo", compare_name)

    assert answer["compare"]["timezone"] == compare_name
    assert answer["time_difference_minutes"] == minutes
    assert answer["time_difference_hours"] == minutes / 60
    assert answer["time_difference_summary"] == summary
