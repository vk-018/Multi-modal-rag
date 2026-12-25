from pathlib import Path
from collections import Counter
from time import perf_counter

import numpy as np

from langchain_core.documents import Document

from src.core.logger import logger

from src.embeddings.text_embedder import TextEmbedder
from src.embeddings.image_embedder import ImageEmbedder
from src.embeddings.embedding_record import (
    EmbeddingRecord,
    Modality
)

from src.embeddings.embedding_utils import (
    validate_embeddings
)


# Map extracted content types to embedding modalities.
CONTENT_MODALITY_MAP: dict[str, Modality] = {
    "text": "text",
    "table": "text",
    "ocr": "text",
    "image": "image"
}


class DocumentEmbedder:
    """
    Generate multimodal embeddings for chunked
    documents using appropriate embedding models.
    """

    def __init__(
        self,
        text_embedder: TextEmbedder | None = None,
        image_embedder: ImageEmbedder | None = None
    ):

        self.text_embedder = (
            text_embedder
            if text_embedder is not None
            else TextEmbedder()
        )

        self.image_embedder = (
            image_embedder
            if image_embedder is not None
            else ImageEmbedder()
        )

    def get_modality(
        self,
        document: Document
    ) -> Modality:
        """
        Determine the embedding modality from
        document metadata.
        """

        content_type = document.metadata.get(
            "content_type",
            "text"
        )

        content_type = str(
            content_type
        ).strip().lower()

        if content_type not in CONTENT_MODALITY_MAP:

            raise ValueError(
                f"Unsupported content type: {content_type}"
            )

        return CONTENT_MODALITY_MAP[content_type]

    def validate_document(
        self,
        document: Document,
        modality: Modality
    ) -> None:
        """
        Validate required document content and metadata
        before embedding generation.
        """

        chunk_id = document.metadata.get("chunk_id")

        if (
            not isinstance(chunk_id, str)
            or not chunk_id.strip()
        ):
            raise ValueError(
                "Document must contain a valid chunk ID"
            )

        if modality == "text":

            if not document.page_content.strip():

                raise ValueError(
                    f"Empty text in chunk: {chunk_id}"
                )

        elif modality == "image":

            image_path = document.metadata.get(
                "image_path"
            )

            if (
                not isinstance(image_path, (str, Path))
                or not str(image_path).strip()
            ):
                raise ValueError(
                    f"Missing image path in chunk: {chunk_id}"
                )

            if not Path(image_path).is_file():

                raise FileNotFoundError(
                    f"Image not found: {image_path}"
                )

    def embed_documents(
        self,
        documents: list[Document]
    ) -> list[EmbeddingRecord]:
        """
        Generate embeddings for mixed document types
        while preserving their original ordering.
        """

        if not documents:
            return []

        start_time = perf_counter()

        logger.info(
            "document_embedding_started",
            document_count=len(documents)
        )

        try:

            text_documents: list[
                tuple[int, Document]
            ] = []

            image_documents: list[
                tuple[int, Document]
            ] = []

            seen_chunk_ids: set[str] = set()

            # Validate and group all documents.
            for index, document in enumerate(documents):

                modality = self.get_modality(document)

                self.validate_document(
                    document,
                    modality
                )

                chunk_id = document.metadata["chunk_id"]

                if chunk_id in seen_chunk_ids:

                    raise ValueError(
                        f"Duplicate chunk ID: {chunk_id}"
                    )

                seen_chunk_ids.add(chunk_id)

                if modality == "text":

                    text_documents.append(
                        (index, document)
                    )

                else:

                    image_documents.append(
                        (index, document)
                    )

            logger.info(
                "document_embedding_grouping_completed",
                text_count=len(text_documents),
                image_count=len(image_documents)
            )

            indexed_records: list[
                tuple[int, EmbeddingRecord]
            ] = []

            # Generate text embedding records.
            if text_documents:

                indexed_records.extend(
                    self._embed_text_documents(
                        text_documents
                    )
                )

            # Generate image embedding records.
            if image_documents:

                indexed_records.extend(
                    self._embed_image_documents(
                        image_documents
                    )
                )

            # Restore the original document ordering.
            indexed_records.sort(
                key=lambda item: item[0]
            )

            records = [
                record
                for _, record in indexed_records
            ]

            modality_counts = Counter(
                record.modality
                for record in records
            )

            logger.info(
                "document_embedding_completed",
                document_count=len(documents),
                embedding_count=len(records),
                embeddings_by_modality=dict(
                    modality_counts
                ),
                duration_seconds=round(
                    perf_counter() - start_time,
                    3
                )
            )

            return records

        except Exception:

            logger.exception(
                "document_embedding_failed",
                document_count=len(documents),
                duration_seconds=round(
                    perf_counter() - start_time,
                    3
                )
            )

            raise

    def _embed_text_documents(
        self,
        indexed_documents: list[
            tuple[int, Document]
        ]
    ) -> list[tuple[int, EmbeddingRecord]]:
        """
        Generate embedding records for text,
        table and OCR documents.
        """

        texts = [
            document.page_content
            for _, document in indexed_documents
        ]

        embeddings = (
            self.text_embedder.embed_documents(texts)
        )

        embeddings = validate_embeddings(
            embeddings,
            expected_dimension=self.text_embedder.dimension,
            expected_count=len(indexed_documents),
            normalized=self.text_embedder.normalize
        )

        records = []

        for (index, document), vector in zip(
            indexed_documents,
            embeddings,
            strict=True
        ):

            record = EmbeddingRecord.from_document(
                document=document,
                vector=vector,
                modality="text",
                model_name=self.text_embedder.model_name,
                normalized=self.text_embedder.normalize
            )

            records.append(
                (index, record)
            )

        return records

    def _embed_image_documents(
        self,
        indexed_documents: list[
            tuple[int, Document]
        ]
    ) -> list[tuple[int, EmbeddingRecord]]:
        """
        Generate embedding records for image documents.
        """

        image_paths = [
            document.metadata["image_path"]
            for _, document in indexed_documents
        ]

        embeddings = (
            self.image_embedder.embed_images(image_paths)
        )

        embeddings = validate_embeddings(
            embeddings,
            expected_dimension=self.image_embedder.dimension,
            expected_count=len(indexed_documents),
            normalized=self.image_embedder.normalize
        )

        records = []

        for (index, document), vector in zip(
            indexed_documents,
            embeddings,
            strict=True
        ):

            record = EmbeddingRecord.from_document(
                document=document,
                vector=vector,
                modality="image",
                model_name=self.image_embedder.model_name,
                normalized=self.image_embedder.normalize
            )

            records.append(
                (index, record)
            )

        return records

    def embed_query(
        self,
        query: str,
        modalities: tuple[Modality, ...] = (
            "text",
            "image"
        )
    ) -> dict[Modality, np.ndarray]:
        """
        Generate query embeddings for the requested
        embedding spaces.
        """

        if not isinstance(query, str):

            raise TypeError(
                "Query must be a string"
            )

        if not query.strip():

            raise ValueError(
                "Query cannot be empty"
            )

        if not modalities:

            raise ValueError(
                "At least one modality is required"
            )

        # Validate all modalities before inference.
        for modality in modalities:

            if modality not in {"text", "image"}:

                raise ValueError(
                    f"Unsupported modality: {modality}"
                )

        embeddings: dict[
            Modality, np.ndarray
        ] = {}

        # Remove duplicate modalities.
        for modality in dict.fromkeys(modalities):

            if modality == "text":

                embeddings["text"] = (
                    self.text_embedder.embed_query(query)
                )

            elif modality == "image":

                embeddings["image"] = (
                    self.image_embedder.embed_query(query)
                )

        return embeddings