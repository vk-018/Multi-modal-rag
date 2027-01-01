
from pathlib import Path    #handles file paths

import pdfplumber        #library used to extract tables
from tabulate import tabulate              #used to convert extracted data into markdown
from langchain_core.documents import Document         #for better representaion of final data

from src.core.logger import logger
from src.utils.files_utils import validate_file


def load_pdf_tables(file_path: str | Path) -> list[Document]:

    """
    Extract tables from a PDF and convert each
    table into a Markdown-based LangChain Document.
    """

    # Normalize the input file path.
    file_path = Path(file_path)

    # Validate file existence.
    # if not file_path.is_file():
    #     raise FileNotFoundError(f"File not found: {file_path}")

    # # Validate file extension.
    # if file_path.suffix.lower() != ".pdf":
    #     raise ValueError("Only PDF files are supported")

    file_path=validate_file(file_path,{".pdf"})
    # Store table-level documents.
    documents: list[Document] = []

    logger.info(
        "pdf_table_loading_started",
        filename=file_path.name
    )

    try:
        # Open the PDF using pdfplumber.
        with pdfplumber.open(file_path) as pdf:

            # Iterate through all pages.
            for page_number, page in enumerate(pdf.pages, start=1):

                # Detect tables with positional information.
                tables = page.find_tables()

                # Process each detected table.
                for table_number, table in enumerate(tables, start=1):

                    # Extract rows and cells.
                    raw_rows = table.extract()      #gets a 2d list outer list is whole table , each inner list is one row

                    if not raw_rows:
                        continue

                    # Clean extracted cell values.
                    rows: list[list[str]] = []

                    for row in raw_rows:

                        cleaned_row = [
                            cell.strip().replace("\n", " ")   #strip , replace new line character ,and none with ""
                            if cell is not None else ""
                            for cell in row
                        ]

                        # Skip completely empty rows.
                        if any(cleaned_row):                  #atleas one column of given row have some value
                            rows.append(cleaned_row)

                    # Require at least one nonempty row.
                    if not rows:
                        continue

                    # Determine the maximum column count.
                    column_count = max(
                        len(row) for row in rows
                    )

                    # Normalize rows to equal lengths. y adding "" in place of mising rows
                    rows = [
                        row + [""] * (
                            column_count - len(row)
                        )
                        for row in rows
                    ]

                    # Escape pipe characters for Markdown.
                    markdown_rows = [
                        [
                            cell.replace("|", r"\|")   #just a preacution to replace | with \| so that if any cell has | 
                                                         #in value it does not count is as extra col
                            for cell in row
                        ]
                        for row in rows
                    ]

                    # Assume the first row contains headers.
                    # Preserve numeric values as strings.
                    markdown_table = tabulate(
                        markdown_rows,
                        headers="firstrow",
                        tablefmt="github",
                        disable_numparse=True
                    )

                    # GitHub-style separators are padded to the widest cell.
                    # Keep the Markdown structure without wasting embedding tokens.
                    lines = markdown_table.splitlines()
                    lines[1] = "|" + "---|" * column_count
                    markdown_table = "\n".join(lines)

                    # Create one Document per table.
                    document = Document(
                        page_content=markdown_table,
                        metadata={
                            "source": file_path.name,
                            "file_path": str(
                                file_path.resolve()
                            ),
                            "file_type": "pdf",
                            "page": page_number,
                            "total_pages": len(pdf.pages),
                            "table_number": table_number,
                            "content_type": "table",
                            "bbox": list(table.bbox),
                            "row_count": len(rows),
                            "column_count": column_count,
                            "rows": rows,
                            "extraction_method": "pdfplumber"
                        }
                    )

                    documents.append(document)

        logger.info(
            "pdf_table_loading_completed",
            filename=file_path.name,
            extracted_tables=len(documents)
        )

        return documents

    except Exception as error:

        # Log errors and propagate them to the caller.
        logger.error(
            "pdf_table_loading_failed",
            filename=file_path.name,
            error=str(error)
        )

        raise
