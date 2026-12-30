from typing import ClassVar

import torch
from torch.nn import functional
from transformers import Sam3TrackerMaskDecoderConfig
from transformers.models.sam3_tracker.modeling_sam3_tracker import (
    Sam3TrackerFeedForward,
    Sam3TrackerTwoWayTransformer,
)
from transformers.models.sam3_tracker_video.modeling_sam3_tracker_video import Sam3TrackerVideoLayerNorm

from ..slot_count import SLOT_COUNT


class PropagationMaskDecoder(torch.nn.Module):
    """
    Decodes the masks of every slot of a bucket at once from the conditioned features of a frame.

    Every slot has tokens of its own and three candidate masks, of which the one with the highest predicted IoU is
    taken.
    """

    CANDIDATE_COUNT: ClassVar[int] = 3

    def __init__(self, config: Sam3TrackerMaskDecoderConfig) -> None:
        """
        Parameters
        ----------
        config : Sam3TrackerMaskDecoderConfig
            Sizes of the mask decoder.
        """
        super().__init__()
        hidden_size: int = config.hidden_size
        self.presence_tokens: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(SLOT_COUNT, hidden_size))
        self.iou_tokens: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(SLOT_COUNT, hidden_size))
        self.mask_tokens: torch.nn.Parameter = torch.nn.Parameter(
            torch.zeros(SLOT_COUNT * self.CANDIDATE_COUNT, hidden_size)
        )
        self.used_codes: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(SLOT_COUNT, hidden_size))
        self.unused_codes: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(SLOT_COUNT, hidden_size))
        self.transformer: Sam3TrackerTwoWayTransformer = Sam3TrackerTwoWayTransformer(config)
        self.fine_projection: torch.nn.Conv2d = torch.nn.Conv2d(hidden_size, hidden_size // 8, kernel_size=1)
        self.middle_projection: torch.nn.Conv2d = torch.nn.Conv2d(hidden_size, hidden_size // 4, kernel_size=1)
        self.middle_upscaling: torch.nn.ConvTranspose2d = torch.nn.ConvTranspose2d(
            hidden_size, hidden_size // 4, kernel_size=2, stride=2
        )
        self.middle_norm: Sam3TrackerVideoLayerNorm = Sam3TrackerVideoLayerNorm(
            hidden_size // 4, data_format="channels_first"
        )
        self.fine_upscaling: torch.nn.ConvTranspose2d = torch.nn.ConvTranspose2d(
            hidden_size // 4, hidden_size // 8, kernel_size=2, stride=2
        )
        self.mask_heads: torch.nn.ModuleList = torch.nn.ModuleList(
            Sam3TrackerFeedForward(hidden_size, hidden_size, hidden_size // 8, 3) for _ in range(self.CANDIDATE_COUNT)
        )
        self.iou_head: Sam3TrackerFeedForward = Sam3TrackerFeedForward(
            hidden_size, config.iou_head_hidden_dim, self.CANDIDATE_COUNT, config.iou_head_depth
        )
        self.presence_head: Sam3TrackerFeedForward = Sam3TrackerFeedForward(hidden_size, hidden_size, 1, 3)

    def forward(
        self,
        conditioned: torch.Tensor,
        position: torch.Tensor,
        fine_features: torch.Tensor,
        middle_features: torch.Tensor,
        is_used: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Decode the masks of a frame.

        Parameters
        ----------
        conditioned : torch.Tensor
            Image features conditioned on the memory, shape (1, C, H, W).
        position : torch.Tensor
            Position code of these features, shape (1, C, H, W).
        fine_features : torch.Tensor
            Image features at four times the resolution, shape (1, C, 4H, 4W).
        middle_features : torch.Tensor
            Image features at twice the resolution, shape (1, C, 2H, 2W).
        is_used : torch.Tensor
            Whether each slot holds an object, shape (M,).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Mask logits of every slot, shape (M, 4H, 4W), the token of each of these masks, shape (M, C), and the
            logit of each object being visible, shape (M,).
        """
        slot_codes: torch.Tensor = torch.where(is_used[:, None], self.used_codes, self.unused_codes)
        mask_tokens: torch.Tensor = self.mask_tokens + slot_codes.repeat_interleave(self.CANDIDATE_COUNT, dim=0)
        tokens: torch.Tensor = torch.cat([self.presence_tokens, self.iou_tokens, mask_tokens])[None, None]
        decoded: tuple[torch.Tensor, torch.Tensor] = self.transformer(
            point_embeddings=tokens,
            image_embeddings=conditioned,
            image_positional_embeddings=position,
            attention_similarity=None,
        )
        presence_tokens, iou_tokens, mask_tokens = torch.split(
            decoded[0][0, 0], [SLOT_COUNT, SLOT_COUNT, SLOT_COUNT * self.CANDIDATE_COUNT]
        )
        features: torch.Tensor = decoded[1].transpose(2, 3).reshape(conditioned.shape)
        candidates: torch.Tensor = self.iou_head(iou_tokens).argmax(dim=1)
        slots: torch.Tensor = torch.arange(SLOT_COUNT, device=candidates.device)
        candidate_tokens: torch.Tensor = mask_tokens.view(SLOT_COUNT, self.CANDIDATE_COUNT, -1)
        kernels: torch.Tensor = torch.stack(
            [head(candidate_tokens[:, index]) for index, head in enumerate(self.mask_heads)], dim=1
        )
        upscaled: torch.Tensor = self._upscale(features, fine_features, middle_features)
        masks: torch.Tensor = torch.einsum("mc,chw->mhw", kernels[slots, candidates], upscaled[0])
        presence: torch.Tensor = self.presence_head(presence_tokens)
        return masks, candidate_tokens[slots, candidates], presence[:, 0]

    def _upscale(
        self, features: torch.Tensor, fine_features: torch.Tensor, middle_features: torch.Tensor
    ) -> torch.Tensor:
        middle: torch.Tensor = self.middle_upscaling(features) + self.middle_projection(middle_features)
        middle = functional.gelu(self.middle_norm(middle))
        return functional.gelu(self.fine_upscaling(middle) + self.fine_projection(fine_features))
