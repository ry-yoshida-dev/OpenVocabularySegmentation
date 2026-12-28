from collections.abc import Callable
from typing import ClassVar, cast

import torch
from transformers import Sam3Model, Sam3VideoModel

from ....memory_tracker.parts import TrackerVisionModule
from ....parts import ImageEncoderModule
from ..model_outputs import Sam3VisionOutput
from .vision import Sam3VisionModule


class Sam3VideoVisionModule(ImageEncoderModule):
    """
    Vision encoder of SAM 3 video: ``pixel_values`` of a mini-batch in, the features the detector reads
    (``Sam3VisionModule``) and the features the tracker reads (``TrackerVisionModule``) out, from one pass of the ViT.

    The tracker features are those of ``get_vision_features_for_tracker`` of the video model: its own neck on the last
    hidden state of the ViT, with the mask decoder projections. The part keeps the methods of the model it was made
    from, since ``Sam3VideoParts.install`` then replaces them.
    """

    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = (*Sam3VisionModule.OUTPUT_NAMES, *TrackerVisionModule.OUTPUT_NAMES)

    def __init__(self, model: Sam3VideoModel, detector: Sam3Model) -> None:
        """
        Parameters
        ----------
        model : Sam3VideoModel
            Loaded SAM 3 video model.
        detector : Sam3Model
            Its detector.
        """
        super().__init__()
        self.model: Sam3VideoModel = model
        self._get_vision_features: Callable[..., Sam3VisionOutput] = detector.get_vision_features
        # transformers annotates the vision output it takes as a tensor.
        self._get_tracker_features: Callable[..., tuple[list[torch.Tensor], list[torch.Tensor]]] = (
            model.get_vision_features_for_tracker
        )

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """
        Encode a mini-batch of frames.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Preprocessed frames, shape (B, 3, S, S).

        Returns
        -------
        tuple[torch.Tensor, ...]
            The detector features of ``Sam3VisionModule``, then the tracker feature maps and their position encodings,
            each of shape (h·w, B, C).

        Raises
        ------
        ValueError
            If the tracker features are not three maps and three position encodings.
        """
        vision: Sam3VisionOutput = self._get_vision_features(pixel_values=cast(torch.FloatTensor, pixel_values))
        maps, positions = self._get_tracker_features(vision)
        if len(maps) != len(TrackerVisionModule.FEATURE_NAMES) or len(positions) != len(maps):
            raise ValueError(
                f"expected 3 tracker feature maps and position encodings. got {len(maps)}, {len(positions)}"
            )
        return (*Sam3VisionModule.detector_features(vision), *maps, *positions)
