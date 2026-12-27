"""The companion's read functions, which the app imports from the companion's checkout."""

from __future__ import annotations
import os
import sys
import json
import logging
import sqlite3
import subprocess
from pathlib import Path

import pytest

from reachy_mini_conversation_app import wire_log, companion

# --- the helper ----------------------------------------------------------------------------

APP_SOURCE = Path(__file__).resolve().parent.parent / "src"
COMPANION_SOURCE_ON_PATH = (
    "import sys, reachy_mini_conversation_app, reachy_mini_conversation_app.companion as c;"
    "print(str(c.src_dir()) in sys.path)"
)


def _import_the_app(tmp_path, tools_folder: str | None) -> subprocess.CompletedProcess[str]:
    """Import the app's package in a fresh interpreter, with a tools folder named or none."""
    env = {k: v for k, v in os.environ.items() if k != "REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY"}
    env["PYTHONPATH"] = str(APP_SOURCE)
    if tools_folder is not None:
        env["REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY"] = tools_folder
    return subprocess.run(
        [sys.executable, "-c", COMPANION_SOURCE_ON_PATH],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )


def test_importing_the_app_puts_the_companions_src_on_the_import_path(tmp_path) -> None:
    """Import the app's package, and find the companion's src on the path."""
    package = tmp_path / "checkout" / "src" / "reachy_companion"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    done = _import_the_app(tmp_path, str(tmp_path / "checkout" / "app_tools"))
    assert done.returncode == 0 and done.stdout.strip() == "True", done.stderr


def test_the_app_does_not_start_when_the_named_folder_has_no_companion(tmp_path) -> None:
    """Fail to import the app's package when the tools folder names a checkout without reachy_companion."""
    done = _import_the_app(tmp_path, str(tmp_path / "nonexistent" / "app_tools"))
    assert done.returncode != 0 and "names no companion" in done.stderr


def test_the_app_does_not_start_without_a_companion(tmp_path) -> None:
    """Fail to import the app's package when no tools folder, and so no companion, is named."""
    done = _import_the_app(tmp_path, None)
    assert done.returncode != 0 and "names no companion" in done.stderr


def test_the_companion_is_found_beside_its_app_tools(companion_on) -> None:
    read = companion.function("base.data_paths", "deployed_commit")
    assert read is not None and read.__module__ == "reachy_companion.base.data_paths"
    assert companion.src_dir() == (companion_on / "src").resolve()


def test_an_older_companion_without_the_function_falls_back(companion_on, caplog) -> None:
    caplog.set_level(logging.WARNING, logger=companion.__name__)
    assert companion.function("base.data_paths", "no_such_read") is None
    assert "no base.data_paths.no_such_read" in caplog.text


# --- the wire log ---------------------------------------------------------------------------


def test_the_deployed_commit_is_the_companions(companion_on) -> None:
    assert (
        wire_log._companion_commit() == companion.function("base.data_paths", "deployed_commit")()
    )


def test_a_new_wire_log_is_incrementally_vacuumed(tmp_path, companion_on) -> None:
    log = wire_log.WireLog(tmp_path / "w" / "wire.db", retention=90)
    log.open_session()
    log.flush()
    db = sqlite3.connect(tmp_path / "w" / "wire.db")
    assert db.execute("PRAGMA auto_vacuum").fetchone()[0] == 2  # INCREMENTAL
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1


def test_the_wire_log_path_is_the_companions(tmp_path, monkeypatch, companion_on) -> None:
    monkeypatch.setattr(wire_log, "_LOG", None)
    monkeypatch.setenv("WIRE_HOME", str(tmp_path))
    monkeypatch.setenv(wire_log.ENV, "$WIRE_HOME/wire.db")  # expanded, as data_paths does
    log = wire_log.from_env()
    assert log is not None and log.path == tmp_path / "wire.db"
    assert wire_log.from_env() is log  # one log per path
    monkeypatch.setenv(wire_log.ENV, "off")
    assert wire_log.from_env() is None


def _kept_days(monkeypatch, tmp_path, days) -> None:
    """Set the companion's turn_retention from a file of this test's own: it reads no environment variable now."""
    monkeypatch.syspath_prepend(str(companion.src_dir()))
    from reachy_companion.base import settings
    from reachy_companion.memory import turn_retention

    monkeypatch.setattr(settings, "MACHINE_PATH", tmp_path / "machine.toml")
    monkeypatch.setattr(settings, "owner_path", lambda: tmp_path / "owner.toml")
    path = tmp_path / "turn_retention.toml"
    path.write_text(f"days = {json.dumps(days)}\n")
    monkeypatch.setattr(turn_retention.RETENTION, "path", path)
    monkeypatch.setattr(turn_retention.RETENTION, "_state", {})


@pytest.mark.parametrize("raw", ["x", 0, 4000])
def test_a_retention_the_supervisor_refuses_keeps_the_log_off(
    tmp_path, monkeypatch, companion_on, raw, caplog
) -> None:
    monkeypatch.setattr(wire_log, "_LOG", None)
    monkeypatch.setenv(wire_log.ENV, str(tmp_path / "wire.db"))
    _kept_days(monkeypatch, tmp_path, raw)
    with caplog.at_level(logging.ERROR, logger=wire_log.__name__):
        assert wire_log.from_env() is None
    assert "wire log: off" in caplog.text and not (tmp_path / "wire.db").exists()
    _kept_days(monkeypatch, tmp_path, 30)
    assert wire_log.retention_days() == 30


# --- the camera: a grab request to the companion (its unit 62b) -----------------------------


@pytest.mark.asyncio
async def test_the_grab_is_the_companions_request(tmp_path, companion_on) -> None:
    """Write the tool's grab through the companion's own request writer.

    A `grab` row with the tool's goal, canceled by the tool at its deadline when nobody answers.
    """
    ask = companion.function("body.grab_request", "ask")
    assert ask is not None and companion.function("body.grab_request", "cancel_all") is not None
    db = tmp_path / "companion.db"
    assert await ask("camera", "held", "what is it?", wait_s=0.05, db=db) == {"status": "timeout"}
    con = sqlite3.connect(db)
    [(kind, status, detail)] = con.execute("SELECT kind, status, detail FROM requests").fetchall()
    con.close()
    assert (kind, status) == ("grab", "canceled")
    assert (
        json.loads(detail)["closer"] == "held" and json.loads(detail)["question"] == "what is it?"
    )


# --- shared constants and helpers (companion ticket 38) --------------------------------------


def test_a_constant_comes_from_the_companion_or_the_default(companion_on) -> None:
    assert companion.value("perception.facing", "NO_SUCH_CONSTANT", 7) == 7
    assert companion.value("perception.facing", "TURN_LEFT_DEFAULT_DEG", 7) == 106.0


def test_the_fallback_literals_equal_the_companions_constants(companion_on) -> None:
    """The fork keeps its own figure for each constant it reads; a pin that the two agree today."""
    from reachy_mini_conversation_app import moves, console

    assert (
        companion.value("perception.facing", "TURN_LEFT_DEFAULT_DEG", None)
        == moves.TURN_LEFT_DEFAULT_DEG
        == 106.0
    )
    assert (
        companion.value("perception.facing", "TURN_RIGHT_DEFAULT_DEG", None)
        == moves.TURN_RIGHT_DEFAULT_DEG
        == 115.0
    )
    assert (
        tuple(companion.value("perception.facing", "TURN_RANGE_DEG", None))
        == moves.TURN_RANGE_DEG
        == (10.0, 160.0)
    )
    assert companion.value("perception.facing", "TURN_SPEED", None) == moves.TURN_SPEED
    assert (
        tuple(companion.value("mood.idle", "BREATHING_SCALE_RANGE", None))
        == console.BREATHING_SCALE_RANGE
    )
    assert companion.value("mood.idle", "BREATHING_PITCH_MAX", None) == console.BREATHING_PITCH_MAX
    from reachy_companion.mood import mood_expression as me  # re-exports the names it had

    assert (
        me.SCALE_RANGE == console.BREATHING_SCALE_RANGE
        and me.PITCH_MAX_RADIANS == console.BREATHING_PITCH_MAX
    )


def test_the_chars_per_token_is_the_companions(companion_on) -> None:
    from reachy_mini_conversation_app import huggingface_realtime as hf

    cfg = {"instructions": "x" * 100, "tools": []}
    assert companion.value("talk.context_size", "CHARS_PER_TOKEN", None) == 4
    assert hf.session_size(cfg).endswith("~25 tokens")  # (100 + len("[]")) // 4


def test_the_model_image_is_sized_as_the_companions_glance(companion_on) -> None:
    """The idle glance sends the camera's frame scaled to the app's own conversation frames."""
    from reachy_mini_conversation_app import model_image

    pytest.importorskip("gi")
    glance_size = companion.function("presence.glance_images", "glance_size")
    long_side = model_image.MODEL_IMAGE.long_side
    assert long_side == companion.value("presence.glance_images", "GLANCE_LONG_SIDE", None)
    for width, height in [
        (1920, 1080),
        (1080, 1920),
        (1056, 1056),
        (640, 480),
        (3, 1),
        (4000, 3001),
        (1057, 33),
    ]:
        assert model_image._target_size(width, height, long_side) == glance_size(width, height)


def test_an_atomic_write_leaves_no_temp_file(tmp_path, companion_on) -> None:
    """Replace a file whole, and leave no temporary file beside it."""
    from reachy_mini_conversation_app.utils import write_text_atomic

    target = tmp_path / "settings.json"
    write_text_atomic(target, "oneé\n")
    write_text_atomic(target, "twoé\n")
    assert target.read_text(encoding="utf-8") == "twoé\n"
    assert [p.name for p in target.parent.iterdir()] == ["settings.json"]


def test_every_name_the_app_reads_from_the_companion_resolves(companion_on) -> None:
    """The names come from the source, so a module moved in the companion fails here, not as a quiet default."""
    import re
    from pathlib import Path

    source = Path(companion.__file__).parent
    reads = {
        (module, name)
        for path in source.rglob("*.py")
        for module, name in re.findall(
            r'companion\.(?:function|value)\(\s*"([\w.]+)",\s*(?:"(\w+)"|name\b)', path.read_text()
        )
        if name
    }
    assert len(reads) >= 15
    missing = sorted(read for read in reads if companion.function(*read) is None)
    assert not missing
