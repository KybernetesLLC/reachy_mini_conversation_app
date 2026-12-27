from pathlib import Path

import pytest

from profile_files import write_profile
from reachy_mini_conversation_app.profile_store import (
    ProfileFormatError,
    read_profile_from_directory,
)


def test_profile_document_round_trip(tmp_path: Path) -> None:
    """Profile metadata and Markdown instructions should round-trip losslessly."""
    profile_directory = tmp_path / "guide"

    write_profile(
        "guide",
        profile_directory,
        '# Role\n\nBe concise and say "hello".',
        ["dance", "dance", "", "# disabled", "move_head"],
        voice="Ono_Anna",
        greeting="Open with a \\tiny greeting.",
    )

    profile = read_profile_from_directory("guide", profile_directory)

    assert profile.instructions == '# Role\n\nBe concise and say "hello".'
    assert profile.default_tools == ("dance", "move_head")
    assert profile.voice == "Ono_Anna"
    assert profile.greeting == "Open with a \\tiny greeting."
    assert profile.hidden is False


@pytest.mark.parametrize(
    ("document", "error"),
    [
        ("Legacy instructions only.\n", "expected TOML front matter"),
        ("+++\nschema_version = 1\ndefault_tools = []\n", "missing closing"),
        (
            "+++\nschema_version = 2\ndefault_tools = []\n+++\nPrompt\n",
            "Unsupported profile schema",
        ),
        (
            "+++\nschema_version = 1\ndefault_tools = 'dance'\n+++\nPrompt\n",
            "expected a list of strings",
        ),
        (
            "+++\nschema_version = 1\ndefault_tools = []\nvoiec = 'Aiden'\n+++\nPrompt\n",
            "Unknown profile metadata",
        ),
        ("+++\nschema_version = 1\ndefault_tools = []\n+++\n", "empty instruction body"),
    ],
)
def test_invalid_profile_document_is_rejected(tmp_path: Path, document: str, error: str) -> None:
    """Malformed or legacy profile documents should fail with a useful error."""
    profile_directory = tmp_path / "invalid"
    profile_directory.mkdir()
    (profile_directory / "profile.md").write_text(document, encoding="utf-8")

    with pytest.raises(ProfileFormatError, match=error):
        read_profile_from_directory("invalid", profile_directory)
