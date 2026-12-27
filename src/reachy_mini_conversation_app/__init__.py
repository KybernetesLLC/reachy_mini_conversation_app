"""The Reachy Mini conversation app, which imports the companion's code from the companion's checkout.

Importing this package puts the companion's ``src`` folder on the import path, once, so that
``reachy_companion`` imports from every module of the app. The folder is found as ``companion.py``
finds it, beside the tools folder that REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY names. The app does not
start without it: it raises when no ``reachy_companion`` is found.
"""

from __future__ import annotations
import sys
import importlib.util

from reachy_mini_conversation_app import companion


def _put_companion_on_the_import_path() -> None:
    """Add the companion's ``src`` to the import path, then check that ``reachy_companion`` imports.

    Raises:
        RuntimeError: when no tools folder is named and no companion is on the path already, or
            when no ``reachy_companion`` package is found.

    """
    source_folder = companion.src_dir()
    if source_folder is not None and str(source_folder) not in sys.path:
        sys.path.insert(0, str(source_folder))
    if importlib.util.find_spec("reachy_companion") is None:
        raise RuntimeError(
            f"{companion.TOOLS_ENV} names no companion with reachy_companion: the app needs its code"
        )


_put_companion_on_the_import_path()
