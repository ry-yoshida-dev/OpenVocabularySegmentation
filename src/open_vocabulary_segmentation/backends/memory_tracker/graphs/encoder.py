from typing import ClassVar

import torch

from ...mask_decoder import SegmenterGraphModule


class MemoryEncoderGraph(SegmenterGraphModule):
    """
    Memory encoder of a video tracker: the main features of a frame and the scaled mask probabilities of its objects
    in, the spatial memory of the frame and its position encoding out, one row per object.

    The tracker scales the masks, adds the occlusion embedding, resamples the memory (EdgeTAM) and stores it in
    bfloat16 outside the graph.
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]] = ("vision_features", "masks")
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = ("memory_features", "memory_position")
    BATCH_AXIS: ClassVar[str] = "batch"

    def __init__(self, memory_encoder: torch.nn.Module) -> None:
        """
        Parameters
        ----------
        memory_encoder : torch.nn.Module
            Memory encoder module of the video model.
        """
        super().__init__()
        self.memory_encoder: torch.nn.Module = memory_encoder

    @property
    def input_names(self) -> tuple[str, ...]:
        return self.INPUT_NAMES

    @property
    def output_names(self) -> tuple[str, ...]:
        return self.OUTPUT_NAMES

    @property
    def dynamic_axes(self) -> dict[str, dict[int, str]]:
        return {name: {0: self.BATCH_AXIS} for name in self.INPUT_NAMES}

    def forward(self, vision_features: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode the memory of the objects of a frame.

        Parameters
        ----------
        vision_features : torch.Tensor
            Main features of the frame, shape (B, C, h, w).
        masks : torch.Tensor
            Scaled mask probabilities, shape (B, 1, H, W).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Spatial memory and its position encoding, shape (B, c, h, w).
        """
        memory_features, memory_position = self.memory_encoder(vision_features, masks)
        return memory_features, memory_position
