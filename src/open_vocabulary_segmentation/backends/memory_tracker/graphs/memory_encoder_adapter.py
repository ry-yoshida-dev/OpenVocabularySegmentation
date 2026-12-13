import torch
from inference_engine import GraphRuntime

from .graph_adapter import GraphAdapter


class MemoryEncoderAdapter(GraphAdapter):
    """
    Stands in for the memory encoder of a video model, running its graph.
    """

    def __init__(self, graph: GraphRuntime) -> None:
        """
        Parameters
        ----------
        graph : GraphRuntime
            Graph of ``MemoryEncoderGraph``.
        """
        super().__init__()
        self._graph: GraphRuntime = graph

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
            Spatial memory and its position encoding.
        """
        outputs: dict[str, torch.Tensor] = self.run(
            self._graph, {"vision_features": vision_features, "masks": masks}, vision_features
        )
        return outputs["memory_features"], outputs["memory_position"]
