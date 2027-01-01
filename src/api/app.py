from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from uuid import uuid4
import shutil

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Request
)

from fastapi.middleware.cors import CORSMiddleware

from fastapi.responses import FileResponse

from src.core.config import config
from src.core.logger import logger

from src.vectorstore import (
    QdrantStore,
    qdrant_session
)

from src.embeddings import DocumentEmbedder

from src.pipeline import (
    run_indexing_pipeline,
    RetrievalPipeline,
    RAGPipeline,
    ConversationalPipeline
)

from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    CitationResponse
)


UPLOAD_DIR = (
    Path(config.STORAGE_DIR) / "uploads"
).resolve()

STORAGE_ROOT = Path(
    config.STORAGE_DIR
).resolve()

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt"
}

MAX_UPLOAD_SIZE = 20 * 1024 * 1024

MAX_SESSIONS = 100


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize shared resources at startup
    and release them at shutdown.
    """

    UPLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with qdrant_session(
        mode=config.QDRANT_MODE
    ) as client:

        store = QdrantStore(
            client=client,
            mode=config.QDRANT_MODE
        )

        store.ensure_collections()

        retrieval = RetrievalPipeline(store)

        rag = RAGPipeline(
            retrieval_pipeline=retrieval
        )

        app.state.store = store

        app.state.embedder = DocumentEmbedder()

        app.state.rag = rag

        app.state.sessions = {}

        # Serialize operations for the local demo.
        app.state.lock = RLock()

        logger.info("api_startup_completed")

        yield

        app.state.sessions.clear()

        logger.info("api_shutdown_completed")


app = FastAPI(
    title="Multimodal RAG API",
    description=(
        "Conversational document question answering "
        "with text and image retrieval."
    ),
    version="1.0.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.get("/health")
def health_check():

    return {
        "status": "ok",
        "service": "multimodal-rag"
    }


@app.post("/documents/upload", status_code=201)
def upload_document(
    request: Request,
    file: UploadFile = File(...)
):

    # Remove directory components from the filename.
    filename = Path(
        (file.filename or "").replace("\\", "/")
    ).name

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail="Unsupported document format"
        )

    document_id = str(uuid4())

    document_dir = UPLOAD_DIR / document_id

    document_dir.mkdir()

    file_path = document_dir / filename

    try:

        # Check file size before saving.
        file.file.seek(0, 2)

        file_size = file.file.tell()

        file.file.seek(0)

        if file_size == 0:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )

        if file_size > MAX_UPLOAD_SIZE:

            raise HTTPException(
                status_code=413,
                detail="Maximum file size is 20 MB"
            )

        # Save the uploaded document.
        with file_path.open("wb") as destination:

            shutil.copyfileobj(
                file.file,
                destination
            )

        # Reuse our existing indexing pipeline.
        with request.app.state.lock:

            result = run_indexing_pipeline(
                file_path=file_path,
                vector_store=request.app.state.store,
                document_id=document_id,
                embedder=request.app.state.embedder
            )

        return result.to_dict()

    except HTTPException:

        shutil.rmtree(
            document_dir,
            ignore_errors=True
        )

        raise

    except Exception:

        logger.exception(
            "document_upload_failed",
            document_id=document_id
        )

        # Remove partially indexed records if possible.
        try:

            with request.app.state.lock:

                request.app.state.store.delete_document(
                    document_id
                )

        except Exception:

            logger.exception(
                "failed_index_cleanup",
                document_id=document_id
            )

        shutil.rmtree(
            document_dir,
            ignore_errors=True
        )

        raise HTTPException(
            status_code=500,
            detail="Document indexing failed"
        )

    finally:

        file.file.close()



@app.get("/documents")
def list_documents(request: Request):

    store = request.app.state.store

    documents = {}

    with request.app.state.lock:

        for modality in ("text", "image"):

            results = store.get_documents(
                modality=modality
            )

            for result in results:

                document_id = result.metadata.get(
                    "document_id"
                )

                if not document_id:

                    continue

                if document_id not in documents:

                    documents[document_id] = {
                        "document_id": document_id,
                        "source": result.source,
                        "text_chunks": 0,
                        "image_chunks": 0
                    }

                if modality == "text":

                    documents[document_id][
                        "text_chunks"
                    ] += 1

                else:

                    documents[document_id][
                        "image_chunks"
                    ] += 1

    return {
        "documents": list(documents.values())
    }


@app.delete("/documents/{document_id}")
def delete_document(
    document_id: str,
    request: Request
):

    store = request.app.state.store

    with request.app.state.lock:

        filters = {
            "document_id": document_id
        }

        count = (
            store.count(
                modality="text",
                filters=filters
            )
            +
            store.count(
                modality="image",
                filters=filters
            )
        )

        if count == 0:

            raise HTTPException(
                status_code=404,
                detail="Document not found"
            )

        store.delete_document(document_id)

        # Remove the original uploaded document.
        document_dir = (
            UPLOAD_DIR / document_id
        ).resolve()

        if (
            document_dir.parent == UPLOAD_DIR
            and document_dir.is_dir()
        ):

            shutil.rmtree(document_dir)

        # Prevent stale document references
        # from remaining in conversation memory.
        request.app.state.sessions.clear()

    return {
        "message": "Document deleted successfully",
        "document_id": document_id
    }



@app.post(
    "/chat",
    response_model=ChatResponse
)
def chat(
    payload: ChatRequest,
    request: Request
):

    state = request.app.state

    query = payload.query.strip()

    if not query:

        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty"
        )

    with state.lock:

        # Create a conversation session.
        if payload.session_id is None:

            if len(state.sessions) >= MAX_SESSIONS:

                raise HTTPException(
                    status_code=429,
                    detail="Session limit reached"
                )

            session_id = str(uuid4())

            state.sessions[session_id] = {
                "document_id": payload.document_id,
                "pipeline": ConversationalPipeline(
                    rag_pipeline=state.rag,
                    max_history=5
                )
            }

        else:

            session_id = payload.session_id

            if session_id not in state.sessions:

                raise HTTPException(
                    status_code=404,
                    detail="Conversation session not found"
                )

        session = state.sessions[session_id]

        # Prevent history from mixing different documents.
        if session["document_id"] != payload.document_id:

            raise HTTPException(
                status_code=400,
                detail=(
                    "Start a new session when "
                    "changing documents"
                )
            )

        filters = None

        if payload.document_id:

            filters = {
                "document_id": payload.document_id
            }

        try:

            result = session["pipeline"].query(
                query=query,
                top_k=payload.top_k,
                image_top_k=payload.image_top_k,
                filters=filters
            )

        except Exception:

            logger.exception(
                "chat_generation_failed",
                session_id=session_id
            )

            # Remove a newly created failed session.
            if payload.session_id is None:

                state.sessions.pop(
                    session_id,
                    None
                )

            raise HTTPException(
                status_code=500,
                detail="Answer generation failed"
            )

        citations = []

        for citation in result.citations:

            image_url = None

            if citation["modality"] == "image":

                image_url = (
                    f"/images/{citation['chunk_id']}"
                )

            citations.append(
                CitationResponse(
                    id=citation["id"],
                    chunk_id=citation["chunk_id"],
                    source=citation["source"],
                    page=citation["page"],
                    modality=citation["modality"],
                    content_type=citation["content_type"],
                    content=(
                        citation["content"]
                        if citation["modality"] == "text"
                        else ""
                    ),
                    image_url=image_url
                )
            )

        return ChatResponse(
            session_id=session_id,
            query=result.query,
            answer=result.answer,
            citations=citations,
            invalid_citations=result.invalid_citations,
            duration_seconds=result.duration_seconds
        )


@app.delete("/chat/{session_id}")
def clear_session(
    session_id: str,
    request: Request
):

    state = request.app.state

    with state.lock:

        session = state.sessions.pop(
            session_id,
            None
        )

        if session is None:

            raise HTTPException(
                status_code=404,
                detail="Session not found"
            )

    return {
        "message": "Conversation cleared"
    }



@app.get("/images/{chunk_id}")
def get_image(
    chunk_id: str,
    request: Request
):

    store = request.app.state.store

    with request.app.state.lock:

        results = store.get_documents(
            modality="image",
            filters={
                "chunk_id": chunk_id
            }
        )

    if not results:

        raise HTTPException(
            status_code=404,
            detail="Image not found"
        )

    image_path = results[0].metadata.get(
        "image_path"
    )

    if not image_path:

        raise HTTPException(
            status_code=404,
            detail="Image path unavailable"
        )

    path = Path(image_path).resolve()

    # Restrict file access to application storage.
    if not path.is_relative_to(STORAGE_ROOT):

        raise HTTPException(
            status_code=403,
            detail="Image access denied"
        )

    if not path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Image file missing"
        )

    mime_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp"
    }

    media_type = mime_types.get(
        path.suffix.lower()
    )

    if media_type is None:

        raise HTTPException(
            status_code=415,
            detail="Unsupported image format"
        )

    return FileResponse(
        path=path,
        media_type=media_type
    )