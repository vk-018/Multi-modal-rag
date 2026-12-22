from pathlib import Path   #	Handles filesystem paths across operating systems

import pymupdf    #will extract text from pdfs 
from langchain_core.documents import Document  #document class represnt extracted data as per page content and metadata

from src.core.logger import logger
from src.utils.files_utils import validate_file

def load_pdf(file_path: str| Path) -> list[Document]:       #Python type hints improve readability, IDE assistance and static analysis, but they do not automatically enforce types at runtime.
    """extract text from  a pdf and return one langchain document 
    per page containing extractable text and metadata   """

    #convert input into path object
    file_path=Path(file_path)

    #check if file exists
    # if not file_path.is_file():
    #     raise FileNotFoundError(f"File not found : {file_path}")

    # #validate the file extension
    # if file_path.suffix.lower() != ".pdf":
    #     raise ValueError("Only pdf files are allowed")

    file_path=validate_file(file_path,{".pdf"})
    #store extracted page level documents
    documents: list[Document]=[]

    logger.info(
        "pdf_loading_started",
        filename=file_path.name
    )

    try:
        with pymupdf.open(file_path) as pdf:   #with this method file auotmatically closes
            if not pdf.is_pdf:
                raise ValueError("Invalid pdf file")   #allow nly pdfs, similarly we can avoid pass protected pdfs
            
            total_pages= len(pdf)   #get total number of pages in pdf

            for page_number,page in enumerate(pdf,start=1):
                text=page.get_text("text", sort=True).strip()  #extract plain text , sort=true attempts natural reading order

                if not text:        #skip pages with no extractable text
                    logger.warning(
                        "empty_page_skipped",
                        filename=file_path.name,
                        page=page_number
                    )
                    continue


                #convert extracted content into a standard langchain document object 
                document=Document(
                    page_content=text,
                    metadata={
                        "source":file_path.name,
                        "file_path":str(file_path.resolve()),
                        "file_type":"pdf",
                        "page_number":page_number,
                        "total_pages":total_pages
                    }
                )

                documents.append(document)   #append the document to the list

            logger.info(
                "pdf_loading_completed",
                filename=file_path.name,
                total_pages=total_pages,
                extracted_pages=len(documents)
            )

            return documents
    except Exception as error:
        #record the error 
        logger.error(
            "pdf_laoding_failed",
            filename=file_path.name,
            error=str(error)
        )
        #allow the calling layer to handle the exception 
        raise 


            


