from typing import ClassVar

import torch

from ...mask_decoder import MaskDecoderModule
from .image_encoder import Sam2FamilyModel, Sam2ImageEncoder


class Sam2MaskDecoderModule(MaskDecoderModule):
    """
    Prompt encoder and mask decoder of SAM 2, EdgeTAM and the SAM 3 tracker with one mask head.

    The one-mask head falls back to the most confident of the three masks when its own mask is unstable, as the
    decoder of these models does outside training.
    """

    FEATURE_NAMES: ClassVar[tuple[str, ...]] = Sam2ImageEncoder.OUTPUT_NAMES

    def __init__(self, model: Sam2FamilyModel, is_multimask: bool) -> None:
        """
        Parameters
        ----------
        model : Sam2FamilyModel
            Loaded image model.
        is_multimask : bool
            Whether the part returns the three-mask head.
        """
        super().__init__(model.prompt_encoder, is_multimask)
        self.model: Sam2FamilyModel = model

    def forward(
        self,
        high_resolution_features_0: torch.Tensor,
        high_resolution_features_1: torch.Tensor,
        image_embeddings: torch.Tensor,
        points: torch.Tensor,
        labels: torch.Tensor,
        mask_input: torch.Tensor,
        has_mask: torch.Tensor,
        attention_similarity: torch.Tensor,
        target_embedding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Decode the masks of a prompt pass.

        Parameters
        ----------
        high_resolution_features_0, high_resolution_features_1 : torch.Tensor
            High-resolution feature maps of one image.
        image_embeddings : torch.Tensor
            Main embedding of one image, shape (1, C, h, w).
        points, labels, mask_input, has_mask, attention_similarity, target_embedding : torch.Tensor
            ``PromptArrays`` of the pass.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Mask logits, shape (1, N, K, 4h, 4w), and predicted IoU, shape (1, N, K).
        """
        sparse, dense = self.prompt_embedding(points, labels, mask_input, has_mask)
        positional: torch.Tensor = self.model.get_image_wide_positional_embeddings()
        masks, iou_scores, _, _ = self.model.mask_decoder(
            image_embeddings=image_embeddings,
            image_positional_embeddings=positional.repeat(image_embeddings.shape[0], 1, 1, 1),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=self.is_multimask,
            high_resolution_features=[high_resolution_features_0, high_resolution_features_1],
            attention_similarity=attention_similarity,
            target_embedding=target_embedding,
        )
        return masks, iou_scores
