from dataclasses import dataclass

from qdrant_client import QdrantClient

from qdrant_client.models import (
    Distance,
    VectorParams
)

from src.core.config import config
from src.core.logger import logger

from src.embeddings.embedding_record import Modality


@dataclass(frozen=True)
class CollectionSpec:
    """
    Define the expected configuration of a
    vector collection.
    """

    name: str

    dimension: int

    modality: Modality

    model_name: str

    def __post_init__(self) -> None:     #this will run just after constructor

        if not self.name.strip():

            raise ValueError(
                "Collection name cannot be empty"
            )

        if self.dimension <= 0:

            raise ValueError(
                "Collection dimension must be positive"
            )

        if self.modality not in {"text", "image"}:

            raise ValueError(
                f"Unsupported modality: {self.modality}"
            )

        if not self.model_name.strip():

            raise ValueError(
                "Model name cannot be empty"
            )


class CollectionManager:
    """
    Manage vector collection creation, routing
    and configuration validation.
    """

    def __init__(
        self,
        client: QdrantClient,
        text_spec: CollectionSpec | None = None,
        image_spec: CollectionSpec | None = None
    ):

        self.client = client

        # Configure the text embedding collection.
        if text_spec is None:

            text_spec = CollectionSpec(
                name=config.TEXT_COLLECTION_NAME,
                dimension=config.TEXT_EMBEDDING_DIMENSION,
                modality="text",
                model_name=config.EMBEDDING_MODEL
            )

        # Configure the image embedding collection.
        if image_spec is None:

            image_spec = CollectionSpec(
                name=config.IMAGE_COLLECTION_NAME,
                dimension=config.IMAGE_EMBEDDING_DIMENSION,
                modality="image",
                model_name=config.IMAGE_EMBEDDING_MODEL
            )

        # Validate modality assignments.
        if text_spec.modality != "text":

            raise ValueError(
                "Invalid text collection modality"
            )

        if image_spec.modality != "image":

            raise ValueError(
                "Invalid image collection modality"
            )

        # Prevent both modalities from accidentally
        # targeting the same collection.
        if text_spec.name == image_spec.name:

            raise ValueError(
                "Text and image collections must "
                "have different names"
            )

        self._specs: dict[Modality, CollectionSpec] = {
            "text": text_spec,
            "image": image_spec
        }

    def get_spec(
        self,
        modality: Modality
    ) -> CollectionSpec:
        """
        Return the collection specification
        associated with a modality.
        """

        if modality not in self._specs:

            raise ValueError(
                f"Unsupported modality: {modality}"
            )

        return self._specs[modality]

    def get_collection_name(
        self,
        modality: Modality
    ) -> str:
        """
        Resolve a modality to its collection name.
        """

        return self.get_spec(modality).name

    def validate_collection(
        self,
        spec: CollectionSpec
    ) -> None:
        """
        Verify that an existing collection matches
        the expected vector configuration.
        """

        collection_info = self.client.get_collection(
            collection_name=spec.name
        )

        vector_config = (
            collection_info.config.params.vectors
        )

        # Our architecture uses one unnamed dense
        # vector configuration per collection.
        if not isinstance(
            vector_config,
            VectorParams
        ):

            raise ValueError(
                f"Collection '{spec.name}' does not "
                "use the expected single-vector configuration"
            )

        # Validate embedding dimension.
        if vector_config.size != spec.dimension:

            raise ValueError(
                f"Collection '{spec.name}' dimension mismatch: "
                f"expected {spec.dimension}, "
                f"received {vector_config.size}"
            )

        # Validate the configured distance metric.
        if vector_config.distance != Distance.COSINE:

            raise ValueError(
                f"Collection '{spec.name}' distance mismatch: "
                f"expected Cosine, "
                f"received {vector_config.distance}"
            )

        logger.info(
            "qdrant_collection_validated",
            collection=spec.name,
            dimension=spec.dimension,
            modality=spec.modality
        )

    def ensure_collection(
        self,
        spec: CollectionSpec
    ) -> None:
        """
        Create a collection if it does not exist.

        Existing collections are validated rather
        than recreated.
        """

        exists = self.client.collection_exists(
            collection_name=spec.name
        )

        if not exists:

            logger.info(
                "qdrant_collection_creation_started",
                collection=spec.name,
                dimension=spec.dimension,
                modality=spec.modality
            )

            self.client.create_collection(
                collection_name=spec.name,
                vectors_config=VectorParams(
                    size=spec.dimension,
                    distance=Distance.COSINE
                )
            )

            logger.info(
                "qdrant_collection_created",
                collection=spec.name
            )

        # Validate both new and existing collections.
        self.validate_collection(spec)

    def ensure_collections(self) -> None:
        """
        Initialize all required modality collections.
        """

        logger.info(
            "qdrant_collections_initialization_started"
        )

        for spec in self._specs.values():

            self.ensure_collection(spec)

        logger.info(
            "qdrant_collections_initialization_completed",
            collection_count=len(self._specs)
        )