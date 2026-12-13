import torch

from ...memory_tracker.graphs import TrackerVisionGraph
from .video_features import Sam3VideoFeatures


class TrackerFeaturesAdapter:
    """
    Stands in for ``get_vision_features_for_tracker`` of a SAM 3 video model, reading the tracker features the vision
    graph already computed.
    """

    def __call__(self, vision_embeds: Sam3VideoFeatures) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """
        Select the tracker features of frames.

        Parameters
        ----------
        vision_embeds : Sam3VideoFeatures
            Features of the detector adapter's ``get_vision_features``.

        Returns
        -------
        tuple[list[torch.Tensor], list[torch.Tensor]]
            Feature maps and their position encodings, each of shape (h·w, B, C).
        """
        outputs: dict[str, torch.Tensor] = vision_embeds.outputs
        return (
            [outputs[name] for name in TrackerVisionGraph.FEATURE_NAMES],
            [outputs[name] for name in TrackerVisionGraph.POSITION_NAMES],
        )
