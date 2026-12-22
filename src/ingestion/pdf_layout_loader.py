from pathlib import Path   #handles and validates files path

import pymupdf
from langchain_core.documents import Document 

from src.core.logger import logger
from src.utils.files_utils import validate_file

def load_pdf_layout(file_path:str|Path) -> list[Document]:

    """extract pdf text blocks along with their positional 
    and formatting metadata"""

    file_path= Path(file_path)   #make it absolute path

    # if not file_path.is_file():
    #     raise FileNotFoundError(f"file not found at {file_path}")

    # if not file_path.suffix.lower() == ".pdf":
    #     raise ValueError("Only pdf files allowed")
    
    file_path=validate_file(file_path,{".pdf"})
    documents: list[Document] = []

    logger.info(
        "pdf_loading_failed",
        filename=file_path.name
    )
    # a pdf containd pages each have blocks , block have lines , lines contain span 
    #A span is a portion of text that shares formatting properties such as font, font size and color.
    try:
        with pymupdf.open(file_path) as pdf:
            if not pdf.is_pdf:
                raise ValueError("only pdf files are allowed")

            for page_number , page in enumerate(pdf,start=1):

                layout= page.get_text(
                    "dict",    #a nested dictionary representation of the page's text layout
                    flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES,   #to block image extraction
                    sort=True
                )

                for block in layout["blocks"]:   #block is by default a key inside dict
                    if block["type"] !=0:      #block type 0 means text . block type 1 menas image as if its a image block skip 
                        continue

                    lines:list[str]=[]      #will contain text
                    font_sizes: list[float]=[]    #will containfont size
                    fonts:set[str]=set()              #will contain unique font name, set to avoid duplicate font names

                    for line in block["lines"]:
                        line_parts:list[str]=[]
                        for span in line["spans"]:
                            text=span["text"]

                            if not text.strip():
                                line_parts.append(text)    #if its a space append it and thenskip all its font related data
                                continue

                            line_parts.append(text)

                            font_sizes.append(span["size"])
                            fonts.add(span["font"])

                        line_text="".join(line_parts).strip()   #again reconsturect the line by combining each span

                        if line_text:
                            lines.append(line_text)   #add that to lines list

                    content="\n".join(lines).strip()    #combines all lines of a block

                    if not content:
                        continue

                    avg_font_size= sum(font_sizes)/len(font_sizes) if font_sizes else 0.0   #caluclete avg font size of each block

                    document=Document(
                        page_content=content,   
                        metadata={
                            "source": file_path.name,
                            "file_path": str(file_path.resolve()),
                            "file_type": "pdf",
                            "page": page_number,
                            "total_pages": len(pdf),
                            "block_number": block["number"],
                            "bbox": list(block["bbox"]),
                            "content_type": "text",
                            "avg_font_size": round(
                                avg_font_size, 2
                            ),
                            "fonts": sorted(fonts),
                            "extraction_method": "layout",
                            # Store page dimensions for positional preprocessing.
                            "page_width": page.rect.width,
                            "page_height": page.rect.height,
                        }
                    )

                    documents.append(document)
            logger.info(
                "pdf_layout_loading_completed",
                filename=file_path.name,
                extracted_blocks=len(documents)
            )

            return documents

    except Exception as error:

        # Log the error and propagate it to the caller.
        logger.error(
            "pdf_layout_loading_failed",
            filename=file_path.name,
            error=str(error)
        )

        raise



    

