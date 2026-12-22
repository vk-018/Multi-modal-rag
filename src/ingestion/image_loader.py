import hashlib   #to generate hashcodes (unique contetn based image identifier in this cae)
from io import BytesIO    #treates raw image bytes as in memory file
from pathlib import Path   #handle file navigation system

import pymupdf
from PIL import Image
from langchain_core.documents import Document

from src.core.config import config
from src.core.logger import logger
from src.utils.files_utils import validate_file

def load_pdf_images(file_path: str|Path,
                    output_dir: str|Path|None=None,
                    min_width:int=50,
                    min_height:int=50)-> list[Document]:
    
    """extract embeddedimages , store unique image files and preserver image placemnt metadata"""


    #normalize input file oath
    file_path= Path(file_path)

    # if not file_path.is_file():
    #     raise FileNotFoundError(f"no file found at {file_path}")

    # if file_path.suffix.lower()!=".pdf":
    #     raise ValueError("only pdf files are allowed")

    file_path=validate_file(file_path, {".pdf"})
    
    #use default storage directory
    if output_dir==None:
        output_dir=config.STORAGE_DIR/ "images"

    output_dir=Path(output_dir)

    #create the directory if it does not exist
    output_dir.mkdir(
        parents=True,     #creates missing parent directories
        exist_ok=True     #prevents error in directory already exists
    )

    #store image-level documents
    documents: list[Document]= []

    logger.info(
        "pdf_image_loading_started",
        file_name=file_path.name
    )

    try:
        with pymupdf.open(file_path) as pdf:
            if not pdf.is_pdf:
                raise ValueError("only pdf files are allowed")

            for page_number, page in enumerate(pdf,start=1):
                images=page.get_images(full=True)    #return a list of tuples

                #avoid processing same xerf twice by creating a set
                processed_xrefs: set[int]= set()
                image_number=0

                for image in images:
                    #get image object reference

                    xref=image[0]    #pdf internally stores contents in objects, xref number is used to access these objects 

                    if xref in processed_xrefs:   #skip duplicates images
                        continue

                    processed_xrefs.add(xref)

                    #find where images appear-This is useful for identifying nearby captions, text and related content.
                    rectangles= page.get_image_rects(xref)    #returns bounding boxes of the images (co-ordinate)

                    #skip refrenced but undisplayed images
                    if not rectangles:
                        continue

                    #extract actual image data
                    image_data= pdf.extract_image(xref)     #returns a dict - with image info

                    if not image_data:
                        continue

                    image_bytes=image_data["image"]    #contains binary representation of the encoded image
                    extension= image_data["ext"]     # eg png , jpg

                    #validate the image using pillow
                    #BytesIO converts those bytes into an in-memory file-like object.
                    with Image.open(BytesIO(image_bytes))as pil_image:
                        width,height= pil_image.size

                        #verify image integrity
                        pil_image.verify()    #Checks the image for structural problems or corruption without fully decoding its pixel data.

                        #skip very small images such as icons
                        if(width <min_width or height < min_height):
                            continue

                        #generate a content based image ID
                        image_hash= hashlib.sha256(image_bytes).hexdigest()  #converting binary data into a fixed length of hexadecimal string 
                        #all similar images get one type of hash code

                        # Use the hash as the filename.
                        image_path = output_dir / (
                            f"{image_hash}.{extension}"     #the hash becomes the file name
                        )

                        # Store only one copy of identical images.
                        if not image_path.exists():
                            image_path.write_bytes(image_bytes)

                        # Preserve every visible image placement.
                        for rect in rectangles:

                            image_number += 1

                            #a document will be created for each image even if its getting repeated 
                            document = Document(
                                page_content="",
                                metadata={
                                    "source": file_path.name,
                                    "file_path": str(
                                        file_path.resolve()
                                    ),
                                    "file_type": "pdf",
                                    "page": page_number,
                                    "total_pages": len(pdf),
                                    "content_type": "image",
                                    "image_number": image_number,
                                    "image_path": str(
                                        image_path.resolve()
                                    ),
                                    "image_hash": image_hash,
                                    "xref": xref,
                                    "width": width,
                                    "height": height,
                                    "format": extension,
                                    "bbox": list(rect),
                                    "extraction_method": "pymupdf"
                                }
                            )

                            documents.append(document)

        logger.info(
            "pdf_image_loading_completed",
            filename=file_path.name,
            extracted_images=len(documents)
        )

        return documents

    except Exception as error:

        # Log errors and propagate them.
        logger.error(
            "pdf_image_loading_failed",
            filename=file_path.name,
            error=str(error)
        )

        raise




