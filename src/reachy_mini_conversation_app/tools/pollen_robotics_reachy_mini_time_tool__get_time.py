"""Tell the current date and time in any timezone.

This module owns the answer to "what time is it". It reads the machine's clock and the timezone
database on disk. The household's timezone belongs to the companion's schedule and is read there.
"""

from __future__ import annotations
import asyncio
from typing import TypedDict
from datetime import UTC, tzinfo, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from reachy_mini_conversation_app import companion
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


# None is the machine's own zone, which datetime.astimezone takes for None.
HOUSEHOLD_ZONE: tzinfo | None = companion.value("base.schedule", "HOUSEHOLD_TZ", None)
MINUTES_PER_HOUR = 60


class UnknownTimezoneError(ValueError):
    """A timezone name that is not in the IANA database."""


class ZoneTime(TypedDict):
    """One moment as a clock on the wall in one timezone reads it."""

    iso: str
    date: str
    time: str
    weekday: str
    timezone: str
    utc_offset_minutes: int
    summary: str


class Comparison(TypedDict):
    """A second timezone's time, and how far it is ahead of the first (negative when behind)."""

    compare: ZoneTime
    time_difference_minutes: int
    time_difference_hours: float
    time_difference_summary: str


class GetTime(Tool):
    """The tool he calls for the time, here or somewhere else."""

    name = "pollen_robotics_reachy_mini_time_tool__get_time"
    description = (
        "Get the current date and time for an IANA timezone, and optionally the difference to a "
        "second timezone. Call this directly whenever the user asks what time it is or the time "
        "somewhere. Pass an IANA name like 'Europe/Paris' or 'Asia/Tokyo' for a named place "
        "(derive it from the place), or leave the timezone empty for the user's own local time. "
        "Do not ask for their city and do not just say you'll check."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "timezone": {
                "type": "string",
                "default": "",
                "description": (
                    "IANA timezone like 'Europe/Paris'. Empty resolves the user's local time."
                ),
            },
            "compare_timezone": {
                "type": "string",
                "default": "",
                "description": "Optional second IANA timezone to compare against.",
            },
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: object) -> dict[str, object]:
        """Return the time now in the timezone asked for, or the household's when none is.

        Args:
            deps: Unused; every tool is called with it.
            **kwargs: The model's arguments, `timezone` and `compare_timezone`.

        Returns:
            What `tell_time` returns, or a single `error` in words for an unknown timezone.

        """
        try:
            # The first use of a timezone reads its file, so it runs off the event loop.
            return await asyncio.to_thread(
                tell_time,
                datetime.now(UTC),
                timezone_name=str(kwargs.get("timezone") or "").strip(),
                compare_name=str(kwargs.get("compare_timezone") or "").strip(),
                household_zone=HOUSEHOLD_ZONE,
            )
        except UnknownTimezoneError as error:
            return {"error": str(error)}


def tell_time(
    moment: datetime, *, timezone_name: str, compare_name: str, household_zone: tzinfo | None
) -> dict[str, object]:
    """Return a moment as one timezone reads it, compared with a second one when named.

    Args:
        moment: The moment to tell, with a timezone.
        timezone_name: An IANA name, or empty for the household's timezone.
        compare_name: An IANA name to compare with, or empty for no comparison.
        household_zone: The household's timezone, or None for the machine's own.

    Returns:
        The fields of a `ZoneTime`, and those of a `Comparison` when a second timezone is named.

    Raises:
        UnknownTimezoneError: Either name is not in the IANA database.

    """
    zone = _load_timezone(timezone_name) if timezone_name else household_zone
    here = _read_clock(moment.astimezone(zone))
    if not compare_name:
        return {**here}
    there = _read_clock(moment.astimezone(_load_timezone(compare_name)))
    return {**here, **_compare_clocks(here, there)}


def _load_timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    # OSError: a region such as "Canada" is a folder in the database, not a timezone.
    except (ZoneInfoNotFoundError, ValueError, OSError) as error:
        raise UnknownTimezoneError(
            f"unknown timezone '{name}'; pass an IANA name like 'Europe/Paris'"
        ) from error


def _read_clock(local: datetime) -> ZoneTime:
    """Return the fields of a moment that is already in its timezone."""
    offset = local.utcoffset()
    zone_name = local.tzinfo.key if isinstance(local.tzinfo, ZoneInfo) else local.tzname()
    return ZoneTime(
        iso=local.isoformat(timespec="seconds"),
        date=local.strftime("%Y-%m-%d"),
        time=local.strftime("%H:%M"),
        weekday=local.strftime("%A"),
        timezone=zone_name or "local",
        utc_offset_minutes=int(offset.total_seconds() // 60) if offset else 0,
        summary=local.strftime("%A, %d %B %Y, %H:%M"),
    )


def _compare_clocks(here: ZoneTime, there: ZoneTime) -> Comparison:
    """Return how far the second timezone's UTC offset is ahead of the first's."""
    difference_minutes = there["utc_offset_minutes"] - here["utc_offset_minutes"]
    return Comparison(
        compare=there,
        time_difference_minutes=difference_minutes,
        time_difference_hours=difference_minutes / MINUTES_PER_HOUR,
        time_difference_summary=_describe_difference(
            here["timezone"], there["timezone"], difference_minutes
        ),
    )


def _describe_difference(zone_name: str, compare_name: str, difference_minutes: int) -> str:
    if difference_minutes == 0:
        return f"{compare_name} has the same current UTC offset as {zone_name}."
    hours, minutes = divmod(abs(difference_minutes), MINUTES_PER_HOUR)
    duration = f"{hours} hour{'' if hours == 1 else 's'}"
    if minutes:
        duration += f" {minutes} minute{'' if minutes == 1 else 's'}"
    direction = "ahead of" if difference_minutes > 0 else "behind"
    return f"{compare_name} is {duration} {direction} {zone_name}."
