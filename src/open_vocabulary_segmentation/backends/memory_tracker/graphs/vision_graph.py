from collections.abc import Callable
from typing import ClassVar, cast

import torch

from ...mask_decoder import ImageEncoderGraph
from ..model_types import MemoryTrackerModel


class TrackerVisionGraph(ImageEncoderGraph):
    """
    Image encoder of a video tracker: ``pixel_values`` of a mini-batch in, the three feature maps the tracker reads and
    their position encodings out, flattened to (h·w, B, C) as ``get_image_features`` of the model returns them.

    The two high-resolution maps are already projected for the mask decoder. The graph keeps the method of the model
    it was made from, since ``MemoryTrackerTowers.install`` then replaces ``get_image_features`` of the instance.
    """

    FEATURE_NAMES: ClassVar[tuple[str, ...]] = (
        "high_resolution_features_0",
        "high_resolution_features_1",
        "vision_features",
    )
    POSITION_NAMES: ClassVar[tuple[str, ...]] = (
        "high_resolution_position_0",
        "high_resolution_position_1",
        "vision_position",
    )
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = (*FEATURE_NAMES, *POSITION_NAMES)

    def __init__(self, model: MemoryTrackerModel) -> None:
        """
        Parameters
        ----------
        model : MemoryTrackerModel
            Loaded video model.
        """
        super().__init__()
        self.model: MemoryTrackerModel = model
        self._get_image_features: Callable[[torch.Tensor], object] = model.get_image_features

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """
        Embed a mini-batch.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Preprocessed frames, shape (B, 3, S, S).

        Returns
        -------
        tuple[torch.Tensor, ...]
            Feature maps from the highest resolution to the main features, then their position encodings, each of
            shape (h·w, B, C).

        Raises
        ------
        TypeError
            If the model does not return its maps as lists.
        ValueError
            If the model does not return three feature maps and three position encodings.
        """
        outputs: object = self._get_image_features(pixel_values)
        maps: list[torch.Tensor] = []
        for kind in ("fpn_hidden_states", "fpn_position_encoding"):
            values: object = getattr(outputs, kind, None)
            if not isinstance(values, list | tuple):
                raise TypeError(f"expected a list of maps as {kind}. got {type(values)}")
            items: list[object] = list(cast(list[object] | tuple[object, ...], values))
            tensors: list[torch.Tensor] = [item for item in items if isinstance(item, torch.Tensor)]
            if len(tensors) != len(items) or len(tensors) != len(self.FEATURE_NAMES):
                raise ValueError(f"expected {len(self.FEATURE_NAMES)} tensors as {kind}. got {len(items)} values")
            maps.extend(tensors)
        return tuple(maps)
