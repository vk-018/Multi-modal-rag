
import pytest

from src.utils.files_utils import validate_file


def test_validate_file(tmp_path):
    """Verify valid file handling."""

    file_path = tmp_path / "sample.txt"
    file_path.write_text("Sample text")

    assert validate_file(
        file_path, {".txt"}
    ) == file_path


def test_missing_file(tmp_path):
    """Verify missing-file handling."""

    with pytest.raises(FileNotFoundError):

        validate_file(
            tmp_path / "missing.txt",
            {".txt"}
        )


def test_unsupported_extension(tmp_path):
    """Verify unsupported extension handling."""

    file_path = tmp_path / "sample.csv"
    file_path.write_text("name,age")

    with pytest.raises(ValueError):
        validate_file(file_path, {".txt"})


def test_uppercase_extension(tmp_path):
    """Verify case-insensitive extension validation."""

    file_path = tmp_path / "sample.TXT"
    file_path.write_text("Sample text")

    assert validate_file(
        file_path, {".txt"}
    ) == file_path
