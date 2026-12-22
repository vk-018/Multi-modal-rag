
from pathlib import Path

from langchain_core.documents import Document

from src.core.logger import logger
from src.utils.files_utils import validate_file


def load_txt(file_path: str | Path) -> list[Document]:
    """
    Read a UTF-8 text file and convert it
    into a standardized LangChain Document.
    """

    # Convert input into a Path object.
    file_path = Path(file_path)

    # Validate file existence.
    # if not file_path.is_file():
    #     raise FileNotFoundError(
    #         f"File not found: {file_path}"
    #     )

    # # Validate file extension.
    # if file_path.suffix.lower() != ".txt":
    #     raise ValueError("Only TXT files are supported")
    
    file_path=validate_file(file_path,{".txt"})
    logger.info(
        "txt_loading_started",
        filename=file_path.name
    )

    try:
        # Read the entire file using UTF-8 encoding.
        # utf-8-sig also handles files containing a UTF-8 BOM.
        content = file_path.read_text(
            encoding="utf-8-sig"
        ).strip()

        # Skip empty files.
        if not content:
            logger.warning(
                "empty_txt",
                filename=file_path.name
            )
            return []

        # Convert content into a LangChain Document.
        document = Document(
            page_content=content,
            metadata={
                "source": file_path.name,
                "file_path": str(file_path.resolve()),
                "file_type": "txt",
                "line_count": len(content.splitlines())
            }
        )

        logger.info(
            "txt_loading_completed",
            filename=file_path.name,
            characters=len(content)
        )

        return [document]

    except Exception as error:

        # Log errors without suppressing them.
        logger.error(
            "txt_loading_failed",
            filename=file_path.name,
            error=str(error)
        )

        raise
