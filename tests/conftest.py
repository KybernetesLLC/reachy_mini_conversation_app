"""Pytest configuration for path setup."""

import os
import sys
import importlib
from pathlib import Path

import pytest

# The app's own source is on the path, so the tests import the branch's code.
PROJECT_ROOT = Path(__file__).parents[1].resolve()
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


# Make tests reproducible by ignoring machine-specific profile/tool env config.
# Without this, importing config during test collection can pick up a developer's
# local .env and fail before tests run.
os.environ["REACHY_MINI_SKIP_DOTENV"] = "1"
os.environ.pop("REACHY_MINI_CUSTOM_PROFILE", None)
os.environ.pop("REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY", None)
os.environ.pop("REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY", None)
# The wire log records only when its path is set: never from a test run, even on the robot.
os.environ.pop("REACHY_COMPANION_WIRE_LOG", None)


# The companion's code (companion ticket 33). The app does not start without it: importing its
# package puts the companion's src on the import path, found beside the app tools folder that
# REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY names. A test run names the checkout in
# REACHY_COMPANION_CHECKOUT, as make land does. The setting is cleared again at once, so that the
# app's config reads no tools folder.
COMPANION_ENV = "REACHY_COMPANION_CHECKOUT"
TOOLS_ENV = "REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY"


def _find_companion_checkout() -> Path:
    """Return the companion checkout that REACHY_COMPANION_CHECKOUT names, or stop the run."""
    checkout = os.environ.get(COMPANION_ENV, "").strip()
    if not checkout:
        raise pytest.UsageError(f"{COMPANION_ENV} names no companion checkout")
    if not (Path(checkout) / "src" / "reachy_companion" / "base" / "data_paths.py").exists():
        raise pytest.UsageError(f"{COMPANION_ENV} names a checkout that lacks reachy_companion")
    return Path(checkout)


def _put_companion_on_the_import_path() -> None:
    """Import the app's package with the companion named, which puts the companion's src on sys.path."""
    os.environ[TOOLS_ENV] = str(_find_companion_checkout() / "app_tools")
    try:
        importlib.import_module("reachy_mini_conversation_app")
    finally:
        del os.environ[TOOLS_ENV]


_put_companion_on_the_import_path()


def _forget_companion() -> None:
    for name in [
        m for m in sys.modules if m == "reachy_companion" or m.startswith("reachy_companion.")
    ]:
        del sys.modules[name]


@pytest.fixture
def companion_on(monkeypatch: pytest.MonkeyPatch):
    """Point the app at the companion checkout the way the deploy does (its app tools folder)."""
    from reachy_mini_conversation_app import companion

    checkout = _find_companion_checkout()
    # The companion's own dependencies are this venv's dev dependencies (pyproject.toml): a missing one
    # fails here, loudly, not as the app's defaults under a read that caches None (companion ticket 218).
    import msgspec  # noqa: F401  (the settings module's)

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(companion, "_found", {})
    monkeypatch.setenv(companion.TOOLS_ENV, str(checkout / "app_tools"))
    _forget_companion()
    yield checkout
    _forget_companion()
