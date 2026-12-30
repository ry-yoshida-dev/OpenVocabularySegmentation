from typing import cast

import torch
from transformers import (
    Sam3TrackerMaskDecoderConfig,
    Sam3TrackerPromptEncoderConfig,
    Sam3TrackerVideoConfig,
    Sam3VisionConfig,
)
from transformers.models.sam3.modeling_sam3 import Sam3VisionNeck
from transformers.models.sam3_tracker.modeling_sam3_tracker import Sam3TrackerPositionalEmbedding

from .frame_features import FrameFeatures
from .mask_memory_encoder import MaskMemoryEncoder
from .memory_attention import MemoryAttention
from .memory_window import MemoryWindow
from .object_masks import ObjectMasks
from .object_pointers import ObjectPointers
from .propagation_mask_decoder import PropagationMaskDecoder


class PropagationNetwork(torch.nn.Module):
    """
    Tracks every object of a bucket at once through a frame, and encodes what is remembered of it.
    """

    def __init__(
        self,
        config: Sam3TrackerVideoConfig,
        mask_decoder_config: Sam3TrackerMaskDecoderConfig,
        pointers: ObjectPointers,
    ) -> None:
        """
        Parameters
        ----------
        config : Sam3TrackerVideoConfig
            Sizes of the tracker.
        mask_decoder_config : Sam3TrackerMaskDecoderConfig
            Sizes and attention implementation of the mask decoder.
        pointers : ObjectPointers
            Projections to object pointers, shared with the prompted objects.
        """
        super().__init__()
        self.neck: Sam3VisionNeck = Sam3VisionNeck(cast(Sam3VisionConfig, config.vision_config))
        self.position_table: Sam3TrackerPositionalEmbedding = Sam3TrackerPositionalEmbedding(
            cast(Sam3TrackerPromptEncoderConfig, config.prompt_encoder_config)
        )
        self.memory_attention: MemoryAttention = MemoryAttention(config)
        self.mask_decoder: PropagationMaskDecoder = PropagationMaskDecoder(mask_decoder_config)
        self.memory_encoder: MaskMemoryEncoder = MaskMemoryEncoder(config)
        self.pointers: ObjectPointers = pointers

    def features_of(self, backbone_features: torch.Tensor) -> FrameFeatures:
        """
        Compute the feature pyramid of tracking.

        Parameters
        ----------
        backbone_features : torch.Tensor
            Backbone output of the frame, shape (1, D, H, W).

        Returns
        -------
        FrameFeatures
            Features of the frame.
        """
        levels, positions = self.neck(backbone_features)
        return FrameFeatures(fine=levels[0], middle=levels[1], embedding=levels[2], position=positions[2])

    def track(self, features: FrameFeatures, window: MemoryWindow, is_used: torch.Tensor) -> ObjectMasks:
        """
        Track the objects of a bucket on a frame.

        Parameters
        ----------
        features : FrameFeatures
            Features of the frame.
        window : MemoryWindow
            What the bucket remembers of other frames.
        is_used : torch.Tensor
            Whether each slot holds an object, shape (M,).

        Returns
        -------
        ObjectMasks
            Prediction of every slot, also of those without object.
        """
        conditioned: torch.Tensor = self.memory_attention(features.embedding, features.position, window)
        decoded: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = self.mask_decoder(
            conditioned, self._decoder_position(features.embedding), features.fine, features.middle, is_used
        )
        mask_logits, tokens, presence_logits = decoded
        return ObjectMasks(mask_logits, presence_logits, self.pointers.of_propagated(tokens, presence_logits > 0))

    def encode_memory(
        self,
        embedding: torch.Tensor,
        mask_logits: torch.Tensor,
        is_used: torch.Tensor,
        is_prompted: torch.Tensor,
        is_present: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode the masks of a bucket on a frame.

        Parameters
        ----------
        embedding : torch.Tensor
            Features of the frame, ``FrameFeatures.embedding``, shape (1, C, H, W).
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
        memory: torch.Tensor = self.memory_encoder(embedding, mask_logits, is_used, is_prompted, is_present)
        return memory

    def _decoder_position(self, embedding: torch.Tensor) -> torch.Tensor:
        height, width = embedding.shape[-2:]
        rows: torch.Tensor = (torch.arange(height, device=embedding.device) + 0.5) / height
        columns: torch.Tensor = (torch.arange(width, device=embedding.device) + 0.5) / width
        grid_y, grid_x = torch.meshgrid(rows, columns, indexing="ij")
        codes: torch.Tensor = self.position_table(torch.stack([grid_x, grid_y], dim=-1))
        return codes.permute(2, 0, 1)[None]
