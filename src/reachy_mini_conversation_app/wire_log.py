"""The wire log's switch in the app: which database, how long to keep it, and which commits.

The log is the companion's (`reachy_companion.speech.wire_log`). Here the app reads what the
companion says about it (`data_paths`, `turn_retention`; its ticket 33) and makes the log: on only
when ``REACHY_COMPANION_WIRE_LOG`` names a database path, for the days the companion's turn
retention gives (``REACHY_COMPANION_TURN_RETENTION_DAYS``, 90). A retention value the supervisor
refuses keeps the log off. Without the companion's reads, the app's own reads below are used.
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from reachy_companion.speech.wire_log import WireLog

from reachy_mini_conversation_app import companion

logger = logging.getLogger(__name__)

ENV = "REACHY_COMPANION_WIRE_LOG"
RETENTION_ENV = (
    "REACHY_COMPANION_TURN_RETENTION_DAYS"  # one setting for kept talk (90, owner 11-08)
)


def retention_days() -> int:
    """Return the days kept: the companion's turn retention.

    Through the companion's read, which raises ValueError for a value it refuses (it stops the
    supervisor); else 90 when unset or not a number.
    """
    read = companion.function("memory.turn_retention", "retention_days_from_env")
    if read is not None:
        return read(os.environ)
    try:
        return max(1, int(os.environ.get(RETENTION_ENV, "90")))
    except ValueError:
        return 90


def _app_commit() -> str | None:
    """Return the fork's commit: it runs from a git checkout on the robot."""
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "--short=8", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _companion_commit() -> str | None:
    """Return the companion's commit, the first word of DEPLOYED_FROM (no .git on the robot)."""
    read = companion.function("base.data_paths", "deployed_commit")
    if read is not None:
        return read()
    try:
        words = (Path.home() / "reachy-companion" / "DEPLOYED_FROM").read_text().split()
        return words[0] if words else None
    except OSError:
        return None


_LOG: WireLog | None = None


def from_env() -> WireLog | None:
    """Return the process's wire log, started on first use, or None when it is off."""
    global _LOG
    named = companion.function("base.data_paths", "wire_log_path")
    if named is not None:
        found = named()
        path = "" if found is None else str(found)
    else:
        path = os.environ.get(ENV, "").strip()
        path = "" if path.lower() == "off" else os.path.expanduser(path)
    if not path:
        return None
    if _LOG is None or str(_LOG.path) != path:
        try:
            days = retention_days()
        except ValueError as exc:  # the supervisor refuses to start on it; the log stays off
            logger.error("wire log: off: %s", exc)
            return None
        _LOG = WireLog(
            path,
            retention_days=days,
            app_commit=_app_commit(),
            companion_commit=_companion_commit(),
        )
    return _LOG


@contextlib.asynccontextmanager
async def tap(conn: Any, **meta: Any) -> AsyncIterator[Any]:
    """Yield ``conn`` recorded while the block runs (or as is when the log is off); close its session after."""
    log = from_env()
    if log is None:
        yield conn
        return
    tapped = log.wrap(conn, **meta)
    try:
        yield tapped
    finally:
        log.close_session(tapped.log_session)
