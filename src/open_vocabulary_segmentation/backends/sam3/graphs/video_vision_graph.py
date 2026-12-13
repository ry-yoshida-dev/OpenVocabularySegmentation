from collections.abc import Callable
from typing import ClassVar, cast

import torch
from transformers import Sam3Model, Sam3VideoModel

from ...mask_decoder import ImageEncoderGraph
from ...memory_tracker.graphs import TrackerVisionGraph
from ..model_outputs import Sam3VisionOutput
from .vision_graph import Sam3VisionGraph


class Sam3VideoVisionGraph(ImageEncoderGraph):
    """
    Vision encoder of SAM 3 video: ``pixel_values`` of a mini-batch in, the features the detector reads
    (``Sam3VisionGraph``) and the features the tracker reads (``TrackerVisionGraph``) out, from one pass of the ViT.

    The tracker features are those of ``get_vision_features_for_tracker`` of the video model: its own neck on the last
    hidden state of the ViT, with the mask decoder projections. The graph keeps the methods of the model it was made
    from, since ``Sam3VideoTowers.install`` then replaces them.
    """

    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = (*Sam3VisionGraph.OUTPUT_NAMES, *TrackerVisionGraph.OUTPUT_NAMES)

    def __init__(self, model: Sam3VideoModel) -> None:
        """
        Parameters
        ----------
        model : Sam3VideoModel
            Loaded SAM 3 video model.

        Raises
        ------
        TypeError
            If the model does not hold a SAM 3 detector.
        """
        super().__init__()
        detector: object = cast(object, model.detector_model)
        if not isinstance(detector, Sam3Model):
            raise TypeError(f"unexpected SAM 3 video detector: {type(detector)}")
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
            The detector features of ``Sam3VisionGraph``, then the tracker feature maps and their position encodings,
            each of shape (h·w, B, C).

        Raises
        ------
        ValueError
            If the tracker features are not three maps and three position encodings.
        """
        vision: Sam3VisionOutput = self._get_vision_features(pixel_values=cast(torch.FloatTensor, pixel_values))
        maps, positions = self._get_tracker_features(vision)
        if len(maps) != len(TrackerVisionGraph.FEATURE_NAMES) or len(positions) != len(maps):
            raise ValueError(
                f"expected 3 tracker feature maps and position encodings. got {len(maps)}, {len(positions)}"
            )
        return (*Sam3VisionGraph.detector_features(vision), *maps, *positions)
