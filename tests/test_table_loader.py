
import pymupdf
import pytest

from src.ingestion.table_loader import load_pdf_tables


def test_load_pdf_tables(tmp_path):
    """Verify table extraction and metadata."""

    file_path = tmp_path / "table.pdf"

    # Create a temporary PDF containing a table.
    with pymupdf.open() as pdf:

        page = pdf.new_page()

        # Define table boundaries.
        x_positions = [50, 200, 350]
        y_positions = [50, 80, 110, 140]

        # Draw vertical table boundaries.
        for x in x_positions:
            page.draw_line(
                (x, 50),
                (x, 140)
            )

        # Draw horizontal table boundaries.
        for y in y_positions:
            page.draw_line(
                (50, y),
                (350, y)
            )

        # Insert table headers.
        page.insert_text((60, 70), "Company")
        page.insert_text((210, 70), "Revenue")

        # Insert the first data row.
        page.insert_text((60, 100), "TCS")
        page.insert_text((210, 100), "500")

        # Insert the second data row.
        page.insert_text((60, 130), "Infosys")
        page.insert_text((210, 130), "400")

        pdf.save(file_path)

    # Extract the generated table.
    documents = load_pdf_tables(file_path)

    # Verify table detection.
    assert len(documents) == 1

    document = documents[0]

    # Verify extracted content.
    assert "Company" in document.page_content
    assert "Infosys" in document.page_content
    assert "400" in document.page_content

    # Verify table metadata.
    assert document.metadata["page"] == 1
    assert document.metadata["content_type"] == "table"
    assert document.metadata["row_count"] == 3
    assert document.metadata["column_count"] == 2

    # Verify row and column relationships.
    assert document.metadata["rows"][2] == [
        "Infosys", "400"
    ]


def test_pdf_without_tables(tmp_path):
    """Verify handling of PDFs without tables."""

    file_path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        # Insert ordinary text without table boundaries.
        page.insert_text((72, 72), "Introduction to RAG")

        pdf.save(file_path)

    assert load_pdf_tables(file_path) == []


def test_missing_table_pdf(tmp_path):
    """Verify missing-file handling."""

    with pytest.raises(FileNotFoundError):
        load_pdf_tables(tmp_path / "missing.pdf")


def test_invalid_table_file_type(tmp_path):
    """Verify unsupported file extension handling."""

    file_path = tmp_path / "sample.txt"
    file_path.write_text("Sample text")

    with pytest.raises(ValueError):
        load_pdf_tables(file_path)
