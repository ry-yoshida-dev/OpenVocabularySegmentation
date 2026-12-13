import torch
from inference_engine import GraphRuntime

from .graph_adapter import GraphAdapter


class MemoryAttentionAdapter(GraphAdapter):
    """
    Stands in for the memory attention of a video model, splitting the concatenated memory into the spatial memory of
    each memory frame and the object pointers the graph takes.

    EdgeTAM gives the memory frame count; for SAM 2 and the SAM 3 tracker every memory frame holds as many tokens as
    the current frame.
    """

    def __init__(self, graph: GraphRuntime) -> None:
        """
        Parameters
        ----------
        graph : GraphRuntime
            Graph of ``MemoryAttentionGraph``.
        """
        super().__init__()
        self._graph: GraphRuntime = graph

    def forward(
        self,
        current_vision_features: torch.Tensor,
        memory: torch.Tensor,
        current_vision_position_embeddings: torch.Tensor,
        memory_posision_embeddings: torch.Tensor,
        num_object_pointer_tokens: int = 0,
        num_spatial_memory_tokens: int = -1,
    ) -> torch.Tensor:
        """
        Condition the current frame on the memory.

        Parameters
        ----------
        current_vision_features, current_vision_position_embeddings : torch.Tensor
            Main features of the current frame and their position encoding, shape (S, B, C).
        memory, memory_posision_embeddings : torch.Tensor
            Spatial memory of every memory frame followed by the object pointers, and their position encoding, shape
            (F·T + P, B, c).
        num_object_pointer_tokens : int, optional
            Pointer count P at the end of the memory.
        num_spatial_memory_tokens : int, optional
            Memory frame count F given by EdgeTAM; otherwise ``-1``, and T is S.

        Returns
        -------
        torch.Tensor
            Conditioned features.

        Raises
        ------
        ValueError
            If the spatial memory does not split into whole frames.
        """
        spatial_count: int = memory.shape[0] - num_object_pointer_tokens
        frame_count: int = (
            num_spatial_memory_tokens
            if num_spatial_memory_tokens > 0
            else spatial_count // current_vision_features.shape[0]
        )
        if frame_count < 1 or spatial_count % frame_count:
            raise ValueError(f"{spatial_count} spatial memory tokens do not split into {frame_count} memory frames.")
        frame_shape: tuple[int, ...] = (frame_count, spatial_count // frame_count, *memory.shape[1:])
        outputs: dict[str, torch.Tensor] = self.run(
            self._graph,
            {
                "vision_features": current_vision_features,
                "vision_position": current_vision_position_embeddings,
                "spatial_memory": memory[:spatial_count].reshape(frame_shape),
                "spatial_memory_position": memory_posision_embeddings[:spatial_count].reshape(frame_shape),
                "object_pointers": memory[spatial_count:],
                "object_pointer_position": memory_posision_embeddings[spatial_count:],
            },
            current_vision_features,
        )
        return outputs["conditioned_features"]
