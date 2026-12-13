from typing import ClassVar, cast

import torch

from ...mask_decoder import SegmenterGraphModule
from ..model_outputs import Sam3ConceptModel


class Sam3TextGraph(SegmenterGraphModule):
    """
    Text encoder of SAM 3 concept segmentation: token ids and their attention mask in, the text features projected to
    the detector width out, one row of ``TEXT_AXIS`` per text.

    ``get_text_features`` attaches the projected features to the text encoder output as ``pooler_output``
    (``PROJECTED_FEATURES_ATTRIBUTE``), which is not part of that output type, so the attribute is read dynamically.
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]] = ("input_ids", "attention_mask")
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = ("text_features",)
    TEXT_AXIS: ClassVar[str] = "texts"
    PROJECTED_FEATURES_ATTRIBUTE: ClassVar[str] = "pooler_output"

    def __init__(self, model: Sam3ConceptModel) -> None:
        """
        Parameters
        ----------
        model : Sam3ConceptModel
            Loaded SAM 3 detector.
        """
        super().__init__()
        self.model: Sam3ConceptModel = model

    @property
    def input_names(self) -> tuple[str, ...]:
        return self.INPUT_NAMES

    @property
    def output_names(self) -> tuple[str, ...]:
        return self.OUTPUT_NAMES

    @property
    def dynamic_axes(self) -> dict[str, dict[int, str]]:
        return {name: {0: self.TEXT_AXIS} for name in self.INPUT_NAMES}

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Encode texts.

        Parameters
        ----------
        input_ids : torch.Tensor
            Token ids, shape (N, L).
        attention_mask : torch.Tensor
            ``1`` for valid tokens, shape (N, L).

        Returns
        -------
        torch.Tensor
            Projected features of every token, shape (N, L, D).

        Raises
        ------
        TypeError
            If the text encoder output lacks the projected features.
        """
        outputs: object = cast(
            object,
            self.model.get_text_features(input_ids=cast(torch.LongTensor, input_ids), attention_mask=attention_mask),
        )
        features: object = getattr(outputs, self.PROJECTED_FEATURES_ATTRIBUTE, None)
        if not isinstance(features, torch.Tensor):
            raise TypeError(f"unexpected text encoder output: {type(outputs)}")
        return features
