import os
from pathlib import Path   #	Handles filesystem paths across operating systems

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]    #__file__	Path of the current Python file
                                                  #resolve()	Converts a path into an absolute path
                                            #parents[2]	Locates our project root from src/core/config.py

load_dotenv(BASE_DIR / ".env")   #load_dotenv()	Loads environment variables from .env


class Config:

    # Application
    #os.getenv() - Reads environment variables with optional default values
    APP_NAME = os.getenv("APP_NAME", "Multimodal RAG")
    APP_ENV = os.getenv("APP_ENV", "development")
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    # Storage
    DATA_DIR = BASE_DIR / os.getenv("DATA_DIR", "data")
    STORAGE_DIR = BASE_DIR / os.getenv("STORAGE_DIR", "storage")

    # Embeddings
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    IMAGE_EMBEDDING_MODEL: str = (
    "openai/clip-vit-base-patch32"
    )

    IMAGE_EMBEDDING_BATCH_SIZE: int = 8

    EMBEDDING_DEVICE: str = "auto"

    EMBEDDING_BATCH_SIZE: int = 32

    NORMALIZE_EMBEDDINGS: bool = True

    # # Vector database
    # QDRANT_URL = os.getenv(
    #     "QDRANT_URL",
    #     "http://localhost:6333"
    # )

    # QDRANT_COLLECTION = os.getenv(
    #     "QDRANT_COLLECTION",
    #     "documents"
    # )

    # Qdrant connection configuration.
    QDRANT_MODE: str = "local"

    QDRANT_PATH: str = "storage/qdrant"

    QDRANT_URL: str = "http://localhost:6333"

    QDRANT_API_KEY: str | None = None

    QDRANT_TIMEOUT: int = 30


    # Collection configuration.
    TEXT_COLLECTION_NAME: str = "text_embeddings"

    IMAGE_COLLECTION_NAME: str = "image_embeddings"


    # Embedding dimensions.
    TEXT_EMBEDDING_DIMENSION: int = 384

    IMAGE_EMBEDDING_DIMENSION: int = 512


    # Vector indexing configuration.
    VECTOR_BATCH_SIZE: int = 100

    # LLM
    OLLAMA_BASE_URL = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    )

    LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")

    # OCR settings.
    OCR_LANGUAGE = os.getenv("OCR_LANGUAGE", "eng")

    OCR_DPI = int(os.getenv("OCR_DPI", "300"))

    OCR_MIN_TEXT_LENGTH = int(
        os.getenv("OCR_MIN_TEXT_LENGTH", "20")
    )

    OCR_TIMEOUT = int(os.getenv("OCR_TIMEOUT", "60"))

    TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")

    # PDF ingestion settings.
    PDF_USE_LAYOUT = (
        os.getenv("PDF_USE_LAYOUT", "true").lower() == "true"
    )

    PDF_EXTRACT_TABLES = (
        os.getenv("PDF_EXTRACT_TABLES", "true").lower() == "true"
    )

    PDF_EXTRACT_IMAGES = (
        os.getenv("PDF_EXTRACT_IMAGES", "true").lower() == "true"
    )

    PDF_ENABLE_OCR = (
        os.getenv("PDF_ENABLE_OCR", "true").lower() == "true"
    )

    TABLE_OVERLAP_THRESHOLD = float(
        os.getenv("TABLE_OVERLAP_THRESHOLD", "0.8")
    )

    # Document preprocessing settings.
    REMOVE_HEADERS_FOOTERS = (
        os.getenv(
            "REMOVE_HEADERS_FOOTERS", "true"
        ).lower() == "true"
    )

    REMOVE_DUPLICATE_DOCUMENTS = (
        os.getenv(
            "REMOVE_DUPLICATE_DOCUMENTS", "true"
        ).lower() == "true"
    )

    FIX_BROKEN_WORDS = (
        os.getenv(
            "FIX_BROKEN_WORDS", "false"
        ).lower() == "true"
    )

    HEADER_FOOTER_MIN_PAGES = int(
        os.getenv("HEADER_FOOTER_MIN_PAGES", "3")
    )

    HEADER_FOOTER_REPEAT_RATIO = float(
        os.getenv("HEADER_FOOTER_REPEAT_RATIO", "0.6")
    )

    HEADER_FOOTER_MARGIN_RATIO = float(
        os.getenv("HEADER_FOOTER_MARGIN_RATIO", "0.08")
    )

     #for token based chunking 
    EMBEDDING_MODEL: str = (
    "sentence-transformers/all-MiniLM-L6-v2"
    )


    CHUNK_SIZE: int = 200
    CHUNK_OVERLAP: int = 30

    CHUNKING_STRATEGY: str = "token_recursive"

    CHAR_CHUNK_SIZE: int = 1000
    CHAR_CHUNK_OVERLAP: int = 150

    # HNSW index configuration.
    HNSW_M: int = 16

    HNSW_EF_CONSTRUCT: int = 100

    HNSW_EF_SEARCH: int = 64

    HNSW_FULL_SCAN_THRESHOLD: int = 10000


    # Vector indexing threshold in KB.
    QDRANT_INDEXING_THRESHOLD: int = 20000


    # Enable payload indexes in server mode.
    QDRANT_ENABLE_PAYLOAD_INDEXES: bool = True

    # LLM configuration
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL",
        "gemini-2.5-flash"
    )


   
config = Config()   #Creates a reusable configuration instance