from typing import ClassVar

import torch

from ...mask_decoder import SegmenterGraphModule


class TrackerMaskDecoderGraph(SegmenterGraphModule):
    """
    Mask decoder of a video tracker with one mask head: the frame features and the prompt embeddings in, the mask
    logits, predicted IoU, output tokens and object score logits out, as the decoder module of the model returns
    them.

    The prompt encoder stays outside the graph: the tracker calls it before the decoder. The batch (objects of a frame)
    and the sparse token count stay dynamic.
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]] = (
        "image_embeddings",
        "image_positional_embeddings",
        "sparse_prompt_embeddings",
        "dense_prompt_embeddings",
        "high_resolution_features_0",
        "high_resolution_features_1",
    )
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = ("masks", "iou_scores", "object_tokens", "object_score_logits")
    BATCH_AXIS: ClassVar[str] = "batch"
    TOKEN_AXIS: ClassVar[str] = "tokens"

    def __init__(self, mask_decoder: torch.nn.Module, is_multimask: bool) -> None:
        """
        Parameters
        ----------
        mask_decoder : torch.nn.Module
            Mask decoder module of the video model.
        is_multimask : bool
            Whether the graph returns the three-mask head (K = 3) or the one-mask head (K = 1).
        """
        super().__init__()
        self.mask_decoder: torch.nn.Module = mask_decoder
        self.is_multimask: bool = is_multimask

    @property
    def input_names(self) -> tuple[str, ...]:
        return self.INPUT_NAMES

    @property
    def output_names(self) -> tuple[str, ...]:
        return self.OUTPUT_NAMES

    @property
    def dynamic_axes(self) -> dict[str, dict[int, str]]:
        axes: dict[str, dict[int, str]] = {name: {0: self.BATCH_AXIS} for name in self.INPUT_NAMES}
        axes["sparse_prompt_embeddings"] = {0: self.BATCH_AXIS, 2: self.TOKEN_AXIS}
        return axes

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_positional_embeddings: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        high_resolution_features_0: torch.Tensor,
        high_resolution_features_1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Decode the masks of the objects of a frame.

        Parameters
        ----------
        image_embeddings : torch.Tensor
            Main features, memory-conditioned on tracking frames, shape (B, C, h, w).
        image_positional_embeddings : torch.Tensor
            Image-wide positional embeddings, shape (B, C, h, w).
        sparse_prompt_embeddings : torch.Tensor
            Point and box embeddings, shape (B, 1, T, C).
        dense_prompt_embeddings : torch.Tensor
            Mask embeddings, shape (B, C, h, w).
        high_resolution_features_0, high_resolution_features_1 : torch.Tensor
            Projected high-resolution feature maps, shape (B, C', h', w').

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            Mask logits (B, 1, K, 4h, 4w), predicted IoU (B, 1, K), output tokens (B, 1, K', C) and object score
            logits (B, 1).
        """
        masks, iou_scores, object_tokens, object_score_logits = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_positional_embeddings=image_positional_embeddings,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            multimask_output=self.is_multimask,
            high_resolution_features=[high_resolution_features_0, high_resolution_features_1],
        )
        return masks, iou_scores, object_tokens, object_score_logits
