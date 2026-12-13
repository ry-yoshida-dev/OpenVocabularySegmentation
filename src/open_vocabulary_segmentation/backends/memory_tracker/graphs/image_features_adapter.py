import torch
from inference_engine import GraphRuntime

from .graph_adapter import GraphAdapter
from .image_features import TrackerImageFeatures
from .vision_graph import TrackerVisionGraph


class ImageFeaturesAdapter:
    """
    Stands in for ``get_image_features`` of a video model, running the vision graph.

    The features keep the dtype of ``pixel_values``, which the model casts to its own precision.
    """

    def __init__(self, graph: GraphRuntime) -> None:
        """
        Parameters
        ----------
        graph : GraphRuntime
            Graph of ``TrackerVisionGraph``.
        """
        self._graph: GraphRuntime = graph

    def __call__(self, pixel_values: torch.Tensor, return_dict: bool = True, **kwargs: object) -> TrackerImageFeatures:
        """
        Embed a mini-batch.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Preprocessed frames, shape (B, 3, S, S).
        return_dict : bool, optional
            Accepted for the call signature of the model; the features are always returned as an object.
        **kwargs : object
            Options of the model's encoder, which a graph does not take.

        Returns
        -------
        TrackerImageFeatures
            Feature maps and their position encodings.
        """
        outputs: dict[str, torch.Tensor] = GraphAdapter.run(self._graph, {"pixel_values": pixel_values}, pixel_values)
        return TrackerImageFeatures(
            fpn_hidden_states=[outputs[name] for name in TrackerVisionGraph.FEATURE_NAMES],
            fpn_position_encoding=[outputs[name] for name in TrackerVisionGraph.POSITION_NAMES],
        )
