import torch

from ....memory_tracker.parts import TrackerVisionModule


class TrackerFeaturesAdapter:
    """
    Stands in for ``get_vision_features_for_tracker`` of a SAM 3 video model, reading the tracker features the vision
    part already computed.
    """

    def __call__(self, vision_embeds: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """
        Select the tracker features of frames.

        Parameters
        ----------
        vision_embeds : dict[str, torch.Tensor]
            Outputs of the vision part, from the detector adapter's ``get_vision_features``.

        Returns
        -------
        tuple[list[torch.Tensor], list[torch.Tensor]]
            Feature maps and their position encodings, each of shape (h·w, B, C).
        """
        return (
            [vision_embeds[name] for name in TrackerVisionModule.FEATURE_NAMES],
            [vision_embeds[name] for name in TrackerVisionModule.POSITION_NAMES],
        )
