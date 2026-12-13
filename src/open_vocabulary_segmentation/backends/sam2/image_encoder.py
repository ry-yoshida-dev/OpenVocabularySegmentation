from typing import ClassVar, cast

import torch
from transformers import EdgeTamModel, Sam2Model, Sam3TrackerModel

from ..mask_decoder import ImageEncoderGraph

type Sam2FamilyModel = Sam2Model | EdgeTamModel | Sam3TrackerModel


class Sam2ImageEncoder(ImageEncoderGraph):
    """
    Image encoder of SAM 2, EdgeTAM and the SAM 3 tracker: two high-resolution feature maps and the main embedding
    per image, the main embedding including the no-memory embedding of single images.
    """

    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = (
        "high_resolution_features_0",
        "high_resolution_features_1",
        "image_embeddings",
    )

    def __init__(self, model: Sam2FamilyModel) -> None:
        """
        Parameters
        ----------
        model : Sam2FamilyModel
            Loaded image model.
        """
        super().__init__()
        self.model: Sam2FamilyModel = model

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Embed a mini-batch.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Preprocessed images, shape (B, 3, S, S).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Features from the highest resolution to the main embedding.

        Raises
        ------
        ValueError
            If the model returns another number of feature maps.
        """
        features: list[torch.Tensor] = self.model.get_image_embeddings(cast(torch.FloatTensor, pixel_values))
        if len(features) != len(self.OUTPUT_NAMES):
            raise ValueError(f"expected {len(self.OUTPUT_NAMES)} feature maps. got {len(features)}")
        return features[0], features[1], features[2]
