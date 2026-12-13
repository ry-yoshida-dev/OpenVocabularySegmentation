from typing import ClassVar

import torch

from ...mask_decoder import SegmenterGraphModule


class MemoryAttentionGraph(SegmenterGraphModule):
    """
    Memory attention of a video tracker: the main features of the current frame conditioned on the spatial memory of
    past frames and on their object pointers.

    The spatial memory keeps one axis per memory frame, (F, T, B, C), so the frame count and the pointer count reach
    the attention as tensor shapes, which stay dynamic in an exported graph. EdgeTAM groups its rotary encoding by
    memory frame and is given the frame count (``is_frame_count_passed``); SAM 2 and the SAM 3 tracker repeat it over
    the whole memory.
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]] = (
        "vision_features",
        "vision_position",
        "spatial_memory",
        "spatial_memory_position",
        "object_pointers",
        "object_pointer_position",
    )
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = ("conditioned_features",)
    BATCH_AXIS: ClassVar[str] = "batch"
    FRAME_AXIS: ClassVar[str] = "memory_frames"
    POINTER_AXIS: ClassVar[str] = "pointers"

    def __init__(self, memory_attention: torch.nn.Module, is_frame_count_passed: bool) -> None:
        """
        Parameters
        ----------
        memory_attention : torch.nn.Module
            Memory attention module of the video model.
        is_frame_count_passed : bool
            Whether the module takes the memory frame count as ``num_spatial_memory_tokens``.
        """
        super().__init__()
        self.memory_attention: torch.nn.Module = memory_attention
        self.is_frame_count_passed: bool = is_frame_count_passed

    @property
    def input_names(self) -> tuple[str, ...]:
        return self.INPUT_NAMES

    @property
    def output_names(self) -> tuple[str, ...]:
        return self.OUTPUT_NAMES

    @property
    def dynamic_axes(self) -> dict[str, dict[int, str]]:
        return {
            "vision_features": {1: self.BATCH_AXIS},
            "vision_position": {1: self.BATCH_AXIS},
            "spatial_memory": {0: self.FRAME_AXIS, 2: self.BATCH_AXIS},
            "spatial_memory_position": {0: self.FRAME_AXIS, 2: self.BATCH_AXIS},
            "object_pointers": {0: self.POINTER_AXIS, 1: self.BATCH_AXIS},
            "object_pointer_position": {0: self.POINTER_AXIS, 1: self.BATCH_AXIS},
        }

    def forward(
        self,
        vision_features: torch.Tensor,
        vision_position: torch.Tensor,
        spatial_memory: torch.Tensor,
        spatial_memory_position: torch.Tensor,
        object_pointers: torch.Tensor,
        object_pointer_position: torch.Tensor,
    ) -> torch.Tensor:
        """
        Condition the current frame on the memory.

        Parameters
        ----------
        vision_features, vision_position : torch.Tensor
            Main features of the current frame and their position encoding, shape (S, B, C).
        spatial_memory, spatial_memory_position : torch.Tensor
            Spatial memory of past frames and its position encoding, temporal encoding included, shape (F, T, B, c).
        object_pointers, object_pointer_position : torch.Tensor
            Object pointer tokens of past frames and their position encoding, shape (P, B, c).

        Returns
        -------
        torch.Tensor
            Conditioned features as the memory attention module returns them.
        """
        frame_count: int = spatial_memory.shape[0]
        memory: torch.Tensor = torch.cat([spatial_memory.flatten(0, 1), object_pointers])
        memory_position: torch.Tensor = torch.cat([spatial_memory_position.flatten(0, 1), object_pointer_position])
        conditioned: torch.Tensor
        if self.is_frame_count_passed:
            conditioned = self.memory_attention(
                current_vision_features=vision_features,
                current_vision_position_embeddings=vision_position,
                memory=memory,
                memory_posision_embeddings=memory_position,
                num_object_pointer_tokens=object_pointers.shape[0],
                num_spatial_memory_tokens=frame_count,
            )
            return conditioned
        conditioned = self.memory_attention(
            current_vision_features=vision_features,
            current_vision_position_embeddings=vision_position,
            memory=memory,
            memory_posision_embeddings=memory_position,
            num_object_pointer_tokens=object_pointers.shape[0],
        )
        return conditioned
