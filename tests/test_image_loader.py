
import pymupdf
import pytest
from PIL import Image
from io import BytesIO

from src.ingestion.image_loader import load_pdf_images


def create_image_bytes(width=200, height=150):
    """Generate an in-memory PNG image for testing."""

    # Create a sample RGB image.
    image = Image.new(
        "RGB",
        (width, height),
        color="blue"
    )

    # Create an in-memory binary stream.
    buffer = BytesIO()

    # Save the image into the stream.
    image.save(buffer, format="PNG")

    return buffer.getvalue()


def test_load_pdf_images(tmp_path):
    """Verify image extraction and metadata."""

    file_path = tmp_path / "sample.pdf"
    output_dir = tmp_path / "images"

    image_bytes = create_image_bytes()

    # Generate a PDF containing an embedded image.
    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_image(
            pymupdf.Rect(50, 50, 250, 200),
            stream=image_bytes
        )

        pdf.save(file_path)

    # Extract the image.
    documents = load_pdf_images(
        file_path,
        output_dir=output_dir
    )

    assert len(documents) == 1

    metadata = documents[0].metadata

    # Verify metadata.
    assert metadata["page"] == 1
    assert metadata["content_type"] == "image"
    assert metadata["width"] == 200
    assert metadata["height"] == 150
    assert len(metadata["bbox"]) == 4

    # Verify that the image was stored.
    assert len(list(output_dir.iterdir())) == 1


def test_duplicate_images(tmp_path):
    """Verify image deduplication across pages."""

    file_path = tmp_path / "duplicate.pdf"
    output_dir = tmp_path / "images"

    image_bytes = create_image_bytes()

    with pymupdf.open() as pdf:

        # Insert the same image on two pages.
        for _ in range(2):

            page = pdf.new_page()

            page.insert_image(
                pymupdf.Rect(50, 50, 250, 200),
                stream=image_bytes
            )

        pdf.save(file_path)

    documents = load_pdf_images(
        file_path,
        output_dir=output_dir
    )

    # Both image placements should be preserved.
    assert len(documents) == 2

    # Only one physical image should be stored.
    assert len(list(output_dir.iterdir())) == 1

    # Both documents should reference the same image.
    assert (
        documents[0].metadata["image_hash"]
        == documents[1].metadata["image_hash"]
    )


def test_small_image_skipped(tmp_path):
    """Verify minimum image dimension filtering."""

    file_path = tmp_path / "small.pdf"

    image_bytes = create_image_bytes(20, 20)

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_image(
            pymupdf.Rect(50, 50, 70, 70),
            stream=image_bytes
        )

        pdf.save(file_path)

    documents = load_pdf_images(
        file_path,
        output_dir=tmp_path / "images"
    )

    assert documents == []


def test_pdf_without_images(tmp_path):
    """Verify handling of text-only PDFs."""

    file_path = tmp_path / "text.pdf"

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Retrieval Augmented Generation"
        )

        pdf.save(file_path)

    assert load_pdf_images(
        file_path,
        output_dir=tmp_path / "images"
    ) == []


def test_missing_pdf(tmp_path):
    """Verify missing-file handling."""

    with pytest.raises(FileNotFoundError):
        load_pdf_images(
            tmp_path / "missing.pdf"
        )


def test_invalid_file_type(tmp_path):
    """Verify unsupported extension handling."""

    file_path = tmp_path / "sample.txt"

    file_path.write_text("Sample text")

    with pytest.raises(ValueError):
        load_pdf_images(file_path)
