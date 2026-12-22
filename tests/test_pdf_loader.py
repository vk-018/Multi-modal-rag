import pymupdf 
import pytest 

from src.ingestion.pdf_loader import load_pdf

def test_load_pdf(tmp_path):            #tmp_path is a built-in pytest fixture that provides a unique temporary directory for each test.
    """verify text extraction and page metadata"""

    # create a temp pdf for testing
    file_path = tmp_path / "test.pdf"

    with pymupdf.open() as pdf:                   #creates a temp pdf file in memory
        page=pdf.new_page()  # create a new page
        page.insert_text(
            (72,72),                 #position in pdf
            "Retrieval Augmented Generation"
        )

        pdf.save(file_path)  # save the pdf

    #execute the pdf loader
    documents= load_pdf(file_path)

    # verify the extracted results 
    assert len(documents)==1

    assert "Retrieval Augmented Generation" in (
        documents[0].page_content
    )

    assert documents[0].metadata["page_number"]==1
    assert documents[0].metadata["source"]=="test.pdf"
    assert documents[0].metadata["total_pages"]==1

def test_missing_pdf(tmp_path):
    """verify handling of non existent files"""
    file_path=tmp_path / "missing.pdf"
    #laoder shd raise file not found error 
    with pytest.raises(FileNotFoundError):     #checks weather a particular exception is raised during the execution of a block of code.
        load_pdf(file_path)

def test_invalid_pdf(tmp_path):
    """verify rejection of unsupported file types"""

    file_path= tmp_path / "sample.txt"
    file_path.write_text("This is a sample text file.")
    with pytest.raises(ValueError):
        load_pdf(file_path)




