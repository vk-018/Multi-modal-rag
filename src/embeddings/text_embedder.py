from functools import lru_cache    #to store once retrived data as cache

import numpy as np   #to handle embeddings as vectors

from sentence_transformers import SentenceTransformer    #to convert text into embeddings

from src.core.config import config
from src.core.logger import logger

from src.embeddings.base_embedder import BaseEmbedder    #base abstract clss
from src.embeddings.embedding_utils import resolve_device      #device hardware information


@lru_cache(maxsize=2)        #the cache key is based on the combination of model_name and device.
def load_text_model(
    model_name: str,
    device: str
) -> SentenceTransformer:
    """
    Load and cache a sentence embedding model.
    """

    logger.info(
        "text_embedding_model_loading_started",
        model=model_name,
        device=device
    )

    model = SentenceTransformer(
        model_name,
        device=device
    )

    model.eval()  #Since we are generating embeddings rather than training the model, we use evaluation mode.

    logger.info(
        "text_embedding_model_loading_completed",
        model=model_name,
        dimension=model.get_embedding_dimension(),
        max_sequence_length=model.max_seq_length   #Maximum number of input tokens the model accepts.
    )

    return model


class TextEmbedder(BaseEmbedder):
    """
    Generate dense text embeddings using
    Sentence Transformers.
    """

    def __init__(
        self,
        model_name: str = config.EMBEDDING_MODEL,
        device: str = config.EMBEDDING_DEVICE,
        batch_size: int = config.EMBEDDING_BATCH_SIZE,
        normalize: bool = config.NORMALIZE_EMBEDDINGS
    ):

        if batch_size <= 0:
            raise ValueError(
                "Batch size must be positive"
            )

        self._model_name = model_name     #The underscore in _model_name indicates that it is intended for internal use. Python does not enforce it as a private variable.
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.normalize = normalize

    #this is lazy loading
    #This implements lazy loading.
    #The model is loaded only when it is actually required, rather than when the object is created.

    @property
    def model(self) -> SentenceTransformer:
        """
        Load the model only when required.
        """

        return load_text_model(
            self._model_name,
            self.device
        )

    @property
    def model_name(self) -> str:

        return self._model_name

    @property
    def dimension(self) -> int:

        return self.model.get_embedding_dimension()

    @property
    def max_sequence_length(self) -> int:

        return self.model.max_seq_length

   #Validates the input before generating embeddings.
    def validate_texts(
        self,
        texts: list[str]
    ) -> None:
        """
        Validate text inputs and prevent silent
        model-input truncation.
        """

        for index, text in enumerate(texts):

            if not isinstance(text, str):    #Ensures every element is a string.
                raise TypeError(
                    f"Text at index {index} must be a string"
                )

            if not text.strip():
                raise ValueError(
                    f"Empty text at index {index}"
                )

            #Converts the text into token IDs using the embedding model's tokenizer.
            token_ids = self.model.tokenizer.encode(    
                text,
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )

            if len(token_ids) > self.max_sequence_length:

                raise ValueError(
                    f"Text at index {index} contains "
                    f"{len(token_ids)} tokens, exceeding "
                    f"the model limit of "
                    f"{self.max_sequence_length}"
                )

    def embed_documents(
        self,
        texts: list[str]
    ) -> np.ndarray:
        """
        Generate embeddings for a collection of texts.
        """

        if not texts:

            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        self.validate_texts(texts)

        logger.info(
            "text_embedding_started",
            text_count=len(texts),
            batch_size=self.batch_size,
            model=self.model_name,
            device=self.device
        )

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,    #L2 normalization converts a vector into a unit vector.
            convert_to_numpy=True,
            show_progress_bar=False
        )

        embeddings = validate_embeddings(
            embeddings,
            expected_dimension=self.dimension,
            expected_count=len(texts),
            normalized=self.normalize
        )

        logger.info(
            "text_embedding_completed",
            embedding_count=len(embeddings),
            dimension=self.dimension
        )

        return embeddings

    def embed_query(
        self,
        query: str
    ) -> np.ndarray:
        """
        Generate an embedding for a single query.
        """

        embeddings = self.embed_documents(
            [query]
        )

        return embeddings[0]

from src.embeddings.embedding_utils import (
    resolve_device,
    validate_embeddings
)