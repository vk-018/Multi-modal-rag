from io import BytesIO

import pymupdf
import pytest

from PIL import Image

from src.embeddings import (
    DocumentEmbedder
)

from src.pipeline import (
    run_indexing_pipeline
)

from src.vectorstore import (
    QdrantStore,
    qdrant_session
)


@pytest.fixture
def multimodal_pdf(tmp_path):

    file_path = tmp_path / "multimodal.pdf"

    image = Image.new(
        "RGB",
        (224, 224),
        color="red"
    )

    image_buffer = BytesIO()

    image.save(
        image_buffer,
        format="PNG"
    )

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 150),

            "Machine learning allows computers "
            "to learn patterns from data."
        )

        page.insert_image(
            pymupdf.Rect(
                72, 220, 296, 444
            ),

            stream=image_buffer.getvalue()
        )

        pdf.save(file_path)

    return file_path


@pytest.mark.integration
def test_complete_indexing_pipeline(
    multimodal_pdf,
    tmp_path
):

    database_path = str(
        tmp_path / "qdrant"
    )

    embedder = DocumentEmbedder()

    # First session: index the actual PDF.
    with qdrant_session(
        mode="local",
        path=database_path
    ) as client:

        store = QdrantStore(
            client=client,
            mode="local"
        )

        result = run_indexing_pipeline(
            file_path=multimodal_pdf,

            vector_store=store,

            embedder=embedder
        )

        assert result.operation == "indexed"

        assert result.text_records > 0

        assert result.image_records > 0

        assert result.total_records == (
            result.text_records
            + result.image_records
        )

        document_id = result.document_id

        filters = {
            "document_id": document_id
        }

        assert store.count(
            "text",
            filters=filters
        ) == result.text_records

        assert store.count(
            "image",
            filters=filters
        ) == result.image_records

    # Second session: retrieve stored vectors.
    with qdrant_session(
        mode="local",
        path=database_path
    ) as client:

        store = QdrantStore(
            client=client,
            mode="local"
        )

        # Text retrieval.
        text_query = embedder.embed_query(
            query="Machine learning",

            modalities=("text",)
        )["text"]

        text_results = store.search(
            query_vector=text_query,

            modality="text",

            model_name=(
                embedder.text_embedder.model_name
            ),

            filters=filters,

            top_k=3
        )

        assert len(text_results) > 0

        assert any(
            "machine learning" in item.content.lower()

            for item in text_results
        )

        # Text-to-image retrieval using CLIP.
        image_query = embedder.embed_query(
            query="A red image",

            modalities=("image",)
        )["image"]

        image_results = store.search(
            query_vector=image_query,

            modality="image",

            model_name=(
                embedder.image_embedder.model_name
            ),

            filters=filters,

            top_k=3
        )

        assert len(image_results) > 0

        # Verify citation-related metadata.
        for item in text_results + image_results:

            assert item.metadata["document_id"] == (
                document_id
            )

            assert item.source == "multimodal.pdf"

            assert item.page == 1

        assert image_results[0].metadata.get(
            "image_path"
        )