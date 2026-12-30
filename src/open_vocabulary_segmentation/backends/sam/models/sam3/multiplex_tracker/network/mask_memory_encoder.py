from typing import ClassVar

import torch
from torch.nn import functional
from transformers import Sam3TrackerVideoConfig
from transformers.models.sam3_tracker_video.modeling_sam3_tracker_video import (
    Sam3TrackerVideoLayerNorm,
    Sam3TrackerVideoMemoryFuser,
)

from ..slot_count import SLOT_COUNT


class MaskMemoryEncoder(torch.nn.Module):
    """
    Encodes the masks of every slot of a bucket on one frame, with its image features, into one mask memory.
    """

    CHANNEL_COUNTS: ClassVar[tuple[int, ...]] = (2 * SLOT_COUNT, 16, 64, 256, 1024)
    """The masks of the slots and which of them were prompted, then the output of each halving of the resolution."""
    PROBABILITY_SCALE: ClassVar[float] = 2.0
    PROBABILITY_BIAS: ClassVar[float] = -1.0

    def __init__(self, config: Sam3TrackerVideoConfig) -> None:
        """
        Parameters
        ----------
        config : Sam3TrackerVideoConfig
            Sizes of the tracker.
        """
        super().__init__()
        hidden_size: int = config.memory_encoder_hidden_size
        self.image_size: int = config.image_size
        halvings: list[torch.nn.Module] = []
        for input_count, output_count in zip(self.CHANNEL_COUNTS[:-1], self.CHANNEL_COUNTS[1:], strict=True):
            halvings += [
                torch.nn.Conv2d(input_count, output_count, kernel_size=3, stride=2, padding=1),
                Sam3TrackerVideoLayerNorm(output_count, eps=1e-6, data_format="channels_first"),
                torch.nn.GELU(),
            ]
        self.mask_downsampling: torch.nn.Sequential = torch.nn.Sequential(
            *halvings, torch.nn.Conv2d(self.CHANNEL_COUNTS[-1], hidden_size, kernel_size=1)
        )
        self.image_projection: torch.nn.Conv2d = torch.nn.Conv2d(hidden_size, hidden_size, kernel_size=1)
        self.fuser: Sam3TrackerVideoMemoryFuser = Sam3TrackerVideoMemoryFuser(config)
        self.absent_codes: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(SLOT_COUNT, hidden_size))

    def forward(
        self,
        embedding: torch.Tensor,
        mask_logits: torch.Tensor,
        is_used: torch.Tensor,
        is_prompted: torch.Tensor,
        is_present: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode one frame.

        Parameters
        ----------
        embedding : torch.Tensor
            Image features of the frame, shape (1, C, H, W).
        mask_logits : torch.Tensor
            Mask of every slot, shape (M, h, w).
        is_used : torch.Tensor
            Whether each slot holds an object, shape (M,).
        is_prompted : torch.Tensor
            Whether the mask of each slot comes from a prompt on this frame, shape (M,).
        is_present : torch.Tensor
            Whether each slot holds an object that is visible, shape (M,).

        Returns
        -------
        torch.Tensor
            Mask memory, shape (1, C, H, W).
        """
        logits: torch.Tensor = functional.interpolate(
            mask_logits[None].float(), size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
        )
        masks: torch.Tensor = logits.sigmoid() * self.PROBABILITY_SCALE + self.PROBABILITY_BIAS
        masks = masks * is_used[None, :, None, None]
        prompted: torch.Tensor = is_prompted[None, :, None, None].to(masks.dtype).expand_as(masks)
        input_size: int = embedding.shape[-1] * 2 ** (len(self.CHANNEL_COUNTS) - 1)
        channels: torch.Tensor = functional.interpolate(
            torch.cat([masks, prompted], dim=1),
            size=(input_size, input_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        encoded_masks: torch.Tensor = self.mask_downsampling(channels.to(embedding.dtype))
        fused: torch.Tensor = self.fuser(self.image_projection(embedding) + encoded_masks)
        absent: torch.Tensor = (~is_present[:, None] * self.absent_codes).sum(dim=0)
        return fused + absent[None, :, None, None]
