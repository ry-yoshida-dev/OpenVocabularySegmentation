from typing import ClassVar, cast

import torch

from ....parts import ImageEncoderModule
from ..model_outputs import Sam3ConceptModel, Sam3VisionOutput


class Sam3VisionModule(ImageEncoderModule):
    """
    Vision encoder of SAM 3 concept segmentation: the three FPN levels the detector reads, from the highest resolution
    to the one the geometry encoder and the DETR encoder attend to, and the position encoding of that level.

    SAM 3 has a fourth FPN level, which the detector does not read and which is not returned; SAM 3.1 has only three.
    """

    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = (
        "backbone_features_0",
        "backbone_features_1",
        "backbone_features_2",
        "position_encoding",
    )

    def __init__(self, model: Sam3ConceptModel) -> None:
        """
        Parameters
        ----------
        model : Sam3ConceptModel
            Loaded SAM 3 detector.
        """
        super().__init__()
        self.model: Sam3ConceptModel = model

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode a mini-batch.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Preprocessed images, shape (B, 3, S, S).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            Feature maps from the highest resolution, then the position encoding of the last one.

        Raises
        ------
        ValueError
            If the model returns fewer feature maps.
        """
        return self.detector_features(
            self.model.get_vision_features(pixel_values=cast(torch.FloatTensor, pixel_values))
        )

    @classmethod
    def detector_features(
        cls, vision: Sam3VisionOutput
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Select the features the detector reads from the output of the vision encoder.

        Parameters
        ----------
        vision : Sam3VisionOutput
            Output of ``get_vision_features``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            The three first FPN levels from the highest resolution, then the position encoding of the third.

        Raises
        ------
        ValueError
            If the vision encoder returns fewer FPN levels.
        """
        level_count: int = len(cls.OUTPUT_NAMES) - 1
        if len(vision.fpn_hidden_states) < level_count:
            raise ValueError(f"expected at least {level_count} FPN levels. got {len(vision.fpn_hidden_states)}")
        first, second, third = vision.fpn_hidden_states[:level_count]
        return first, second, third, vision.fpn_position_encoding[level_count - 1]
