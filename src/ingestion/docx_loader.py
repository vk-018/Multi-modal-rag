
from pathlib import Path    # to handle path manipulations

from docx import Document as DocxDocument   
from langchain_core.documents import Document

from src.core.logger import logger
from src.utils.files_utils import validate_file

def load_docx(file_path: str | Path) -> list[Document]:
    """
    Extract text from a DOCX file and return
    a standardized LangChain Document.
    """

    # Convert input into a Path object.
    file_path = Path(file_path)

    # # Validate file existence.
    # if not file_path.is_file():
    #     raise FileNotFoundError(
    #         f"File not found: {file_path}"
    #     )

    # # Validate file extension.
    # if file_path.suffix.lower() != ".docx":
    #     raise ValueError("Only DOCX files are supported")


    file_path=validate_file(file_path,{".docx"})
    
    logger.info(
        "docx_loading_started",
        filename=file_path.name
    )

    try:
        # Open the Word document.
        docx = DocxDocument(file_path)

        # Store extracted paragraphs.
        paragraphs: list[str] = []

        for paragraph in docx.paragraphs:

            # Remove leading and trailing whitespace.
            text = paragraph.text.strip()

            # Skip empty paragraphs.
            if not text:
                continue

            paragraphs.append(text)

        # Preserve paragraph boundaries.
        content = "\n\n".join(paragraphs)

        # Return an empty list if no text was extracted.
        if not content:
            logger.warning(
                "empty_docx",
                filename=file_path.name
            )
            return []

        # Convert into a LangChain Document.
        document = Document(
            page_content=content,
            metadata={    # no page number in DOCX, so we use paragraph count instead
                "source": file_path.name,
                "file_path": str(file_path.resolve()),
                "file_type": "docx",
                "paragraph_count": len(paragraphs)
            }
        )

        logger.info(
            "docx_loading_completed",
            filename=file_path.name,
            paragraphs=len(paragraphs),
            characters=len(content)
        )

        return [document]

    except Exception as error:

        # Log the error and pass it to the caller.
        logger.error(
            "docx_loading_failed",
            filename=file_path.name,
            error=str(error)
        )

        raise
