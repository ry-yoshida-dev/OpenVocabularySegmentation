from typing import ClassVar

import torch
from transformers import SamModel

from ...mask_decoder import MaskDecoderModule
from .image_encoder import SamImageEncoder


class SamMaskDecoderModule(MaskDecoderModule):
    """
    Prompt encoder and mask decoder of SAM with one mask head.
    """

    FEATURE_NAMES: ClassVar[tuple[str, ...]] = SamImageEncoder.OUTPUT_NAMES

    def __init__(self, model: SamModel, is_multimask: bool) -> None:
        """
        Parameters
        ----------
        model : SamModel
            Loaded model.
        is_multimask : bool
            Whether the part returns the three-mask head.
        """
        super().__init__(model.prompt_encoder, is_multimask)
        self.model: SamModel = model

    def forward(
        self,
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
        image_embeddings : torch.Tensor
            Embedding of one image, shape (1, C, h, w).
        points, labels, mask_input, has_mask, attention_similarity, target_embedding : torch.Tensor
            ``PromptArrays`` of the pass.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Mask logits, shape (1, N, K, 4h, 4w), and predicted IoU, shape (1, N, K).
        """
        sparse, dense = self.prompt_embedding(points, labels, mask_input, has_mask)
        positional: torch.Tensor = self.model.get_image_wide_positional_embeddings()
        masks, iou_scores = self.model.mask_decoder(
            image_embeddings=image_embeddings,
            image_positional_embeddings=positional.repeat(image_embeddings.shape[0], 1, 1, 1),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=self.is_multimask,
            attention_similarity=attention_similarity,
            target_embedding=target_embedding,
        )
        return masks, iou_scores
