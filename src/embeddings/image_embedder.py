from pathlib import Path     #helps with file path handling
from functools import lru_cache    #helps in caching time taking o/p

import torch        #for tensor operations
import numpy as np

from PIL import Image, ImageOps    #
#image loads and converts image whereas ImageOps handles image transformation such as orientaion correction
from transformers import CLIPModel, CLIPProcessor
#clip model egenrates image and text embeddings
#prepares images and text for the model 

from src.core.config import config
from src.core.logger import logger

from src.embeddings.base_embedder import BaseEmbedder  #base class that we created 
from src.embeddings.embedding_utils import resolve_device   #to generate device hardware info

from collections.abc import Iterator, Sequence
from typing import TypeVar

import numpy as np

from src.embeddings.embedding_utils import (
    resolve_device,
    iter_batches,
    validate_embeddings
)

@lru_cache(maxsize=2)
def load_image_model(
    model_name: str,
    device: str
) -> tuple[CLIPModel, CLIPProcessor]:
    """
    Load and cache the CLIP model and processor.
    """

    logger.info(
        "image_embedding_model_loading_started",
        model=model_name,
        device=device
    )

    model = CLIPModel.from_pretrained(
        model_name
    )

    processor = CLIPProcessor.from_pretrained(
        model_name
    )

    model = model.to(device)

    model.eval()    #Switches the model from training mode to evaluation mode.

    logger.info(
        "image_embedding_model_loading_completed",
        model=model_name,
        dimension=model.config.projection_dim
    )

    return model, processor


class ImageEmbedder(BaseEmbedder):
    """
    Generate image and text embeddings within
    CLIP's shared multimodal embedding space.
    """

    def __init__(
        self,
        model_name: str = config.IMAGE_EMBEDDING_MODEL,
        device: str = config.EMBEDDING_DEVICE,
        batch_size: int = config.IMAGE_EMBEDDING_BATCH_SIZE,
        normalize: bool = config.NORMALIZE_EMBEDDINGS
    ):

        if batch_size <= 0:
            raise ValueError(
                "Batch size must be positive"
            )

        self._model_name = model_name
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.normalize = normalize

    @property
    def model(self) -> CLIPModel:

        model, _ = load_image_model(
            self._model_name,
            self.device
        )

        return model

    @property
    def processor(self) -> CLIPProcessor:

        _, processor = load_image_model(
            self._model_name,
            self.device
        )

        return processor

    @property
    def model_name(self) -> str:

        return self._model_name

    @property
    def dimension(self) -> int:

        return self.model.config.projection_dim

    @property
    def max_sequence_length(self) -> int:

        return (
            self.model.config.text_config
            .max_position_embeddings
        )

    def load_image(
        self,
        image_path: str | Path
    ) -> Image.Image:
        """
        Load an image and convert it to RGB.
        """

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        with Image.open(image_path) as image:

            # Correct orientation using EXIF metadata.
            image = ImageOps.exif_transpose(image)

            # Ensure consistent RGB channels.
            return image.convert("RGB")

    def prepare_embeddings(
        self,
        features: torch.Tensor
    ) -> np.ndarray:
        """
        Normalize model features and convert them
        into float32 NumPy arrays.
        """

        features = features.float()     #converts the tensor into 32 bit floating point format

        #L2 normalization
        if self.normalize:

            features = torch.nn.functional.normalize(
                features,
                p=2,
                dim=-1
            )

        embeddings = (
            features.detach()     #Disconnects tensor from computational graph
            .cpu()     #Moves tensor to CPU memory
            .numpy()    #Converts tensor into NumPy array
        )

        return np.asarray(
            embeddings,
            dtype=np.float32
        )

    def embed_images(
        self,
        image_paths: list[str | Path]
    ) -> np.ndarray:
        """
        Generate visual embeddings for images.
        """

        if not image_paths:

            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        logger.info(
            "image_embedding_started",
            image_count=len(image_paths),
            batch_size=self.batch_size,
            device=self.device
        )

        batches: list[np.ndarray] = []

        for batch_paths in iter_batches(
            image_paths,
            self.batch_size
        ):

            images = [
                self.load_image(path)
                for path in batch_paths
            ]

            # Apply CLIP image preprocessing.
            inputs = self.processor(
                images=images,
                return_tensors="pt"
            )

            inputs = inputs.to(self.device)

            # Execute inference without gradients.
            with torch.inference_mode():

                features = self.model.get_image_features(
                    pixel_values=inputs["pixel_values"]
                )

                # Support Transformers versions that
                # return a model output instead of a tensor.
                if not isinstance(features, torch.Tensor):
                    features = features.pooler_output

            embeddings = self.prepare_embeddings(
                features
            )

            batches.append(embeddings)

        result = np.concatenate(
            batches,
            axis=0
        )

        result = validate_embeddings(
            result,
            expected_dimension=self.dimension,
            expected_count=len(image_paths),
            normalized=self.normalize
        )

        logger.info(
            "image_embedding_completed",
            embedding_count=len(result),
            dimension=self.dimension
        )

        return result

    def embed_query(
        self,
        query: str
    ) -> np.ndarray:
        """
        Generate a text embedding compatible
        with CLIP image embeddings.
        """

        if not isinstance(query, str):
            raise TypeError(
                "Query must be a string"
            )

        if not query.strip():
            raise ValueError(
                "Query cannot be empty"
            )

        # Validate the actual input sequence length.
        token_ids = self.processor.tokenizer.encode(
            query,
            add_special_tokens=True,
            truncation=False,
            verbose=False
        )

        if len(token_ids) > self.max_sequence_length:

            raise ValueError(
                f"Query contains {len(token_ids)} tokens, "
                f"exceeding the CLIP limit of "
                f"{self.max_sequence_length}"
            )

        inputs = self.processor(
            text=[query],
            return_tensors="pt",
            padding=True,
            truncation=False
        )

        inputs = inputs.to(self.device)

        with torch.inference_mode():

            features = self.model.get_text_features(
                **inputs
            )

            if not isinstance(features, torch.Tensor):
                features = features.pooler_output

        embeddings = self.prepare_embeddings(
            features
        )

        embeddings = validate_embeddings(
            embeddings,
            expected_dimension=self.dimension,
            expected_count=1,
            normalized=self.normalize
        )

        return embeddings[0]

