
from pathlib import Path   #handles paths 

import cv2       #for iage pre processing
import numpy as np      #to deal with tensors
import pymupdf                   #helps in extracting info from pdfs
import pytesseract                            #pyhton wrapperfor tesseract

from PIL import Image                       #used for validating images
from langchain_core.documents import Document         #for better representation of extracted data
from pytesseract import Output

from src.core.config import config
from src.core.logger import logger
from src.utils.files_utils import validate_file


# Configure the executable if a custom path is provided.
if config.TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = (
        config.TESSERACT_CMD
    )


def preprocess_image(image: Image.Image) -> np.ndarray:    #accepts pillowimage and returns numpy array
    """
    Prepare a PIL image for OCR using grayscale,
    noise reduction and automatic thresholding.(ie diffrentiate background fom text , remove useless contrast)
    """

    # Convert the PIL image into a NumPy array.
    image_array = np.array(image.convert("RGB"))     #convert image into array - each pixel will get represented by these 3 colors 

    # Convert RGB image into grayscale.(as color info is generally irrelevant)    - there is formula to convert rgb into grey
    gray = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2GRAY
    )

    # Reduce noise while preserving text edges.
    denoised = cv2.medianBlur(gray, 3)

    # Apply automatic Otsu thresholding.   - converts gray scale image into binary (black or white) , hence we 
    #it helps in diffentiating text from background

    #it return two value one T: threshold used to diffrentiate and second is binary that is processed image
    _, binary = cv2.threshold(
        denoised,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary


def extract_image_text(
    image: Image.Image,
    language: str | None = None,
    preprocess: bool = True
) -> tuple[str, float]:
    """
    Extract text and average word-level OCR confidence.
    """

    # Use the configured language if none is supplied.
    language = language or config.OCR_LANGUAGE

    # Optionally preprocess the input image.
    processed_image = (
        preprocess_image(image)
        if preprocess else image
    )

    # Extract structured OCR results.
    data = pytesseract.image_to_data(
        processed_image,
        lang=language,
        config="--oem 3 --psm 3",   #ocr engine mode and page segementation both set to automatic
        output_type=Output.DICT,
        timeout=config.OCR_TIMEOUT      #Specifies the maximum execution time in seconds for the OCR o
    )

    
    #image_to_data() provides structured information about recognized words, their positions, confidence scores and document hierarchy.

    # Group recognized words into their original lines.
    lines: dict[tuple[int, int, int, int], list[str]] = {}

    # Store valid word-level confidence scores.
    confidence_scores: list[float] = []

    for index, word in enumerate(data["text"]):

        word = word.strip()

        if not word:
            continue

        confidence = float(data["conf"][index])    #get index of corresponding word

        # Ignore entries without valid word confidence.
        if confidence < 0:
            continue

        # Identify the line to which the word belongs.
        line_key = (
            data["page_num"][index],
            data["block_num"][index],
            data["par_num"][index],
            data["line_num"][index]
        )

        # Initialize the line if it does not exist.
        lines.setdefault(line_key, []).append(word)

        confidence_scores.append(confidence)

    # Reconstruct text while preserving line boundaries.
    text = "\n".join(
        " ".join(words)
        for words in lines.values()
    )

    # Calculate average word-level confidence.
    avg_confidence = (
        sum(confidence_scores) / len(confidence_scores)
        if confidence_scores else 0.0
    )

    return text, round(avg_confidence, 2)


def load_pdf_ocr(
    file_path: str | Path,
    force_ocr: bool = False
) -> list[Document]:
    """
    Apply OCR to PDF pages containing insufficient
    native text, or every page when force_ocr is enabled.
    """

    file_path = Path(file_path)

    # Validate file existence.
    # if not file_path.is_file():
    #     raise FileNotFoundError(
    #         f"File not found: {file_path}"
    #     )

    # # Validate file extension.
    # if file_path.suffix.lower() != ".pdf":
    #     raise ValueError("Only PDF files are supported")
    
    file_path= validate_file(file_path, {".pdf"})
    documents: list[Document] = []

    logger.info(
        "pdf_ocr_started",
        filename=file_path.name
    )

    try:
        with pymupdf.open(file_path) as pdf:

            if not pdf.is_pdf:
                raise ValueError("Invalid PDF file")

            if pdf.needs_pass:
                raise ValueError("PDF requires a password")

            for page_number, page in enumerate(
                pdf, start=1
            ):

                # Check for existing native text.   i.e use direct extraction method 
                native_text = page.get_text("text").strip()

                # Count non-whitespace characters.
                text_length = len(
                    "".join(native_text.split())   #creates list of all the words then tae theor lenght
                )

                # Skip pages containing sufficient native text.
                if (
                    not force_ocr
                    and text_length >= config.OCR_MIN_TEXT_LENGTH
                ):
                    continue

                logger.info(
                    "ocr_page_processing",
                    filename=file_path.name,
                    page=page_number
                )

                # Render the PDF page into an RGB image.
                pixmap = page.get_pixmap(
                    dpi=config.OCR_DPI,    #dots per inch -> more dpi better resolution
                    colorspace=pymupdf.csRGB,
                    alpha=False
                )

                # Convert raw pixel data into a PIL image.
                image = Image.frombytes(
                    "RGB",
                    (pixmap.width, pixmap.height),
                    pixmap.samples
                )

                # Extract recognized text and confidence.
                text, confidence = extract_image_text(image)

                # Skip pages where OCR finds no text.
                if not text.strip():

                    logger.warning(
                        "ocr_empty_page",
                        page=page_number
                    )

                    continue

                # Create a standardized LangChain Document.
                document = Document(
                    page_content=text,
                    metadata={
                        "source": file_path.name,
                        "file_path": str(file_path.resolve()),
                        "file_type": "pdf",
                        "page": page_number,
                        "total_pages": len(pdf),
                        "content_type": "text",
                        "extraction_method": "ocr",
                        "ocr_engine": "tesseract",
                        "ocr_language": config.OCR_LANGUAGE,
                        "ocr_confidence": confidence,
                        "dpi": config.OCR_DPI
                    }
                )

                documents.append(document)

        logger.info(
            "pdf_ocr_completed",
            filename=file_path.name,
            extracted_pages=len(documents)
        )

        return documents

    except Exception as error:

        # Log errors without suppressing them.
        logger.error(
            "pdf_ocr_failed",
            filename=file_path.name,
            error=str(error)
        )

        raise
