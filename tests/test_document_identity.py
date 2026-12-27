import pytest

from src.utils.document_identity import (
    generate_file_hash,
    generate_document_id,
    resolve_document_id,
    generate_indexed_chunk_id
)


def test_stable_file_hash(tmp_path):

    file = tmp_path / "sample.txt"

    file.write_text("Machine learning")

    assert generate_file_hash(file) == (
        generate_file_hash(file)
    )


def test_file_hash_changes(tmp_path):

    file = tmp_path / "sample.txt"

    file.write_text("Version one")

    old_hash = generate_file_hash(file)

    file.write_text("Version two")

    new_hash = generate_file_hash(file)

    assert old_hash != new_hash


def test_identical_file_contents(tmp_path):

    first = tmp_path / "first.txt"

    second = tmp_path / "second.txt"

    first.write_text("Identical content")

    second.write_text("Identical content")

    assert generate_file_hash(first) == (
        generate_file_hash(second)
    )


def test_stable_document_id(tmp_path):

    file = tmp_path / "sample.txt"

    file.write_text("Version one")

    old_id = generate_document_id(file)

    file.write_text("Version two")

    new_id = generate_document_id(file)

    assert old_id == new_id


def test_different_document_paths(tmp_path):

    first = tmp_path / "first.txt"

    second = tmp_path / "second.txt"

    assert generate_document_id(first) != (
        generate_document_id(second)
    )


def test_explicit_document_id(tmp_path):

    result = resolve_document_id(
        file_path=tmp_path / "sample.txt",
        document_id="document_001"
    )

    assert result == "document_001"


def test_default_document_id(tmp_path):

    file = tmp_path / "sample.txt"

    assert resolve_document_id(file) == (
        generate_document_id(file)
    )


def test_empty_document_id(tmp_path):

    with pytest.raises(ValueError):

        resolve_document_id(
            file_path=tmp_path / "sample.txt",
            document_id=""
        )


def test_missing_file_hash(tmp_path):

    with pytest.raises(FileNotFoundError):

        generate_file_hash(
            tmp_path / "missing.txt"
        )


def test_stable_indexed_chunk_id():

    first = generate_indexed_chunk_id(
        "document_001",
        "chunk_001"
    )

    second = generate_indexed_chunk_id(
        "document_001",
        "chunk_001"
    )

    assert first == second


def test_document_scoped_chunk_id():

    first = generate_indexed_chunk_id(
        "document_001",
        "chunk_001"
    )

    second = generate_indexed_chunk_id(
        "document_002",
        "chunk_001"
    )

    assert first != second