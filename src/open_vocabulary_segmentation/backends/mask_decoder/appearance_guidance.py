from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from inference_engine import HostUploader
from torch.nn import functional

from ...object_prompt import ObjectAppearance


@dataclass(frozen=True, eq=False)
class AppearanceGuidance:
    """
    Similarity of object appearances to every location of an image embedding, and the decoder inputs of PerSAM
    derived from it.

    Attributes
    ----------
    similarity : torch.Tensor
        Cosine similarity of each appearance to each embedding location as float32, shape (A, h, w).
    embeddings : torch.Tensor
        Appearance embeddings as float32 on the device of the image embedding, shape (A, C).
    """

    STANDARD_DEVIATION_FLOOR: ClassVar[float] = 1e-6

    similarity: torch.Tensor
    embeddings: torch.Tensor

    @classmethod
    def build(cls, appearances: Sequence[ObjectAppearance], image_embedding: torch.Tensor) -> "AppearanceGuidance":
        """
        Compare appearances with the main embedding of an image.

        Parameters
        ----------
        appearances : Sequence[ObjectAppearance]
            Appearances of the checkpoint that embedded the image.
        image_embedding : torch.Tensor
            Main image embedding, shape (1, C, h, w).

        Raises
        ------
        ValueError
            If there is no appearance or an appearance has another channel count than the embedding.

        Returns
        -------
        AppearanceGuidance
            Similarity maps and embeddings on the device of the image embedding.
        """
        if not appearances:
            raise ValueError("at least one appearance is needed.")
        channel_count: int = int(image_embedding.shape[1])
        if any(appearance.embedding.shape[0] != channel_count for appearance in appearances):
            raise ValueError(
                f"appearances must have {channel_count} channels. "
                + f"got {[appearance.embedding.shape[0] for appearance in appearances]}"
            )
        features: torch.Tensor = image_embedding[0].float()
        height: int = int(features.shape[1])
        width: int = int(features.shape[2])
        embeddings: torch.Tensor = HostUploader.move(
            torch.from_numpy(np.stack([appearance.embedding for appearance in appearances])), features.device
        )
        similarity: torch.Tensor = functional.normalize(embeddings, dim=1) @ functional.normalize(
            features.flatten(1), dim=0
        )
        return cls(similarity=similarity.reshape(len(appearances), height, width), embeddings=embeddings)

    @property
    def attention_similarity(self) -> torch.Tensor:
        """
        Bias of the cross-attention from the prompt tokens to the image: the sigmoid of the standardized similarity.

        Returns
        -------
        torch.Tensor
            Shape (A, 1, 1, h * w), one bias per decoded prompt broadcast over heads and tokens.
        """
        flat: torch.Tensor = self.similarity.flatten(1)
        standardized: torch.Tensor = (flat - flat.mean(dim=1, keepdim=True)) / flat.std(dim=1, keepdim=True).clamp(
            min=self.STANDARD_DEVIATION_FLOOR
        )
        return standardized.sigmoid()[:, None, None]

    @property
    def target_embedding(self) -> torch.Tensor:
        """
        Embedding added to the prompt tokens before every decoder layer.

        Returns
        -------
        torch.Tensor
            Shape (1, A, 1, C), one embedding per decoded prompt broadcast over tokens.
        """
        return self.embeddings[None, :, None]
