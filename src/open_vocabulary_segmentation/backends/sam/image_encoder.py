from typing import ClassVar

import torch
from transformers import SamModel

from ..mask_decoder import ImageEncoderGraph


class SamImageEncoder(ImageEncoderGraph):
    """
    Image encoder of SAM: one image embedding per image.
    """

    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = ("image_embeddings",)

    def __init__(self, model: SamModel) -> None:
        """
        Parameters
        ----------
        model : SamModel
            Loaded model.
        """
        super().__init__()
        self.model: SamModel = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Embed a mini-batch.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Preprocessed images, shape (B, 3, S, S).

        Returns
        -------
        torch.Tensor
            Image embeddings, shape (B, C, h, w).
        """
        embeddings: torch.Tensor = self.model.get_image_embeddings(pixel_values)
        return embeddings
