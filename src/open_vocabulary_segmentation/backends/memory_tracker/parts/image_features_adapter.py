import torch
from inference_engine import ModelRuntime

from .adapter import RuntimeAdapter
from .image_features import TrackerImageFeatures
from .vision import TrackerVisionModule


class ImageFeaturesAdapter:
    """
    Stands in for ``get_image_features`` of a video model, running the vision part.

    The features keep the dtype of ``pixel_values``, which the model casts to its own precision.
    """

    def __init__(self, part: ModelRuntime) -> None:
        """
        Parameters
        ----------
        part : ModelRuntime
            Part of ``TrackerVisionModule``.
        """
        self._part: ModelRuntime = part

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
            Options of the model's encoder, which a part does not take.

        Returns
        -------
        TrackerImageFeatures
            Feature maps and their position encodings.
        """
        outputs: dict[str, torch.Tensor] = RuntimeAdapter.run(self._part, {"pixel_values": pixel_values}, pixel_values)
        return TrackerImageFeatures(
            fpn_hidden_states=[outputs[name] for name in TrackerVisionModule.FEATURE_NAMES],
            fpn_position_encoding=[outputs[name] for name in TrackerVisionModule.POSITION_NAMES],
        )
