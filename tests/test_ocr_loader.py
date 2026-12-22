
import pymupdf
import pytest
import pytesseract

import numpy as np

from PIL import Image

from src.ingestion.ocr_loader import (
    preprocess_image,
    extract_image_text,
    load_pdf_ocr
)


def test_preprocess_image():
    """Verify image preprocessing output."""

    # Generate a sample RGB image.
    image = Image.new(
        "RGB",
        (200, 100),
        color="white"
    )

    result = preprocess_image(image)

    # Verify grayscale dimensions.
    assert result.shape == (100, 200)

    # Verify that the image is binary.
    assert set(np.unique(result)).issubset({0, 255})


def test_extract_image_text(monkeypatch):
    """Verify OCR reconstruction without running Tesseract."""

    # Simulate a structured Tesseract response.
    mock_data = {
        "text": ["", "Hello", "World"],
        "conf": [-1, 90, 80],
        "page_num": [1, 1, 1],
        "block_num": [0, 1, 1],
        "par_num": [0, 1, 1],
        "line_num": [0, 1, 1]
    }

    # Replace the real OCR function during this test.
    monkeypatch.setattr(
        pytesseract,
        "image_to_data",
        lambda *args, **kwargs: mock_data
    )

    image = Image.new("RGB", (200, 100), "white")

    text, confidence = extract_image_text(image)

    assert text == "Hello World"
    assert confidence == 85.0


def test_native_pdf_skipped(tmp_path):
    """Verify that native text pages do not require OCR."""

    file_path = tmp_path / "native.pdf"

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Retrieval Augmented Generation combines "
            "information retrieval and generation."
        )

        pdf.save(file_path)

    assert load_pdf_ocr(file_path) == []


def test_missing_pdf(tmp_path):
    """Verify missing-file handling."""

    with pytest.raises(FileNotFoundError):
        load_pdf_ocr(tmp_path / "missing.pdf")


def test_invalid_file_type(tmp_path):
    """Verify unsupported file extension handling."""

    file_path = tmp_path / "sample.txt"
    file_path.write_text("Sample text")

    with pytest.raises(ValueError):
        load_pdf_ocr(file_path)


def test_scanned_pdf_ocr(tmp_path):
    """Integration test using the real OCR engine."""

    # Skip if the Tesseract executable is unavailable.
    try:
        pytesseract.get_tesseract_version()

    except pytesseract.TesseractNotFoundError:
        pytest.skip("Tesseract is not installed")

    if "eng" not in pytesseract.get_languages():
        pytest.skip("English OCR language is unavailable")

    file_path = tmp_path / "scanned.pdf"

    # Generate a digital page and render it as an image.
    with pymupdf.open() as source_pdf:

        page = source_pdf.new_page()

        page.insert_text(
            (72, 100),
            "HELLO WORLD",
            fontsize=32
        )

        pixmap = page.get_pixmap(dpi=200)

        image_bytes = pixmap.tobytes("png")

    # Create an image-only PDF.
    with pymupdf.open() as scanned_pdf:

        page = scanned_pdf.new_page()

        page.insert_image(
            page.rect,
            stream=image_bytes
        )

        scanned_pdf.save(file_path)

    # Execute actual OCR.
    documents = load_pdf_ocr(file_path)

    assert len(documents) == 1

    assert "HELLO WORLD" in (
        documents[0].page_content.upper()
    )

    assert documents[0].metadata["page"] == 1

    assert (
        documents[0].metadata["extraction_method"]
        == "ocr"
    )

    assert (
        0 <= documents[0].metadata["ocr_confidence"] <= 100
    )
