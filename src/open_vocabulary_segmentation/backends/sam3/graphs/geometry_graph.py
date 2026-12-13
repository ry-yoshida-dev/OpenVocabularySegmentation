from typing import ClassVar, cast

import torch

from ...mask_decoder import SegmenterGraphModule
from ..exemplar_tensors import ExemplarTensors
from ..model_outputs import Sam3ConceptModel
from .vision_graph import Sam3VisionGraph


class Sam3GeometryGraph(SegmenterGraphModule):
    """
    Geometry encoder of SAM 3 concept segmentation for the boxes of one image: normalized CXCYWH boxes, their labels
    and the image features the encoder pools from in, one token per box followed by the CLS token out.

    The box count stays dynamic, the batch is one image: the encoder pools the boxes with ``roi_align`` from a list of
    boxes per image, whose length an exported graph fixes. Boxes labeled ``PADDING_LABEL`` are masked out as
    ``Sam3Model`` masks them; their tokens follow the CLS token.
    """

    BOX_INPUT_NAMES: ClassVar[tuple[str, ...]] = ("boxes", "box_labels")
    FEATURE_NAMES: ClassVar[tuple[str, ...]] = Sam3VisionGraph.OUTPUT_NAMES[-2:]
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = ("geometry_features", "geometry_mask")
    BOX_AXIS: ClassVar[str] = "boxes"
    PADDING_LABEL: ClassVar[int] = ExemplarTensors.PADDING_LABEL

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
        return (*self.BOX_INPUT_NAMES, *self.FEATURE_NAMES)

    @property
    def output_names(self) -> tuple[str, ...]:
        return self.OUTPUT_NAMES

    @property
    def dynamic_axes(self) -> dict[str, dict[int, str]]:
        return {name: {1: self.BOX_AXIS} for name in self.BOX_INPUT_NAMES}

    def forward(
        self,
        boxes: torch.Tensor,
        box_labels: torch.Tensor,
        backbone_features_2: torch.Tensor,
        position_encoding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode the boxes of one image.

        Parameters
        ----------
        boxes : torch.Tensor
            Normalized CXCYWH boxes, shape (1, M, 4).
        box_labels : torch.Tensor
            ``1`` for positive, ``0`` for negative and ``PADDING_LABEL`` for ignored boxes, shape (1, M).
        backbone_features_2 : torch.Tensor
            Last FPN level the detector reads, shape (1, D, h, w).
        position_encoding : torch.Tensor
            Position encoding of that level, shape (1, D, h, w).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Tokens, shape (1, M + 1, D), and ``1`` for valid tokens, shape (1, M + 1).

        Raises
        ------
        TypeError
            If the geometry encoder output lacks its tokens or mask.
        """
        is_padding: torch.Tensor = box_labels == self.PADDING_LABEL
        outputs: object = cast(
            object,
            self.model.geometry_encoder(
                box_embeddings=boxes,
                box_mask=~is_padding,
                box_labels=torch.where(is_padding, torch.zeros_like(box_labels), box_labels),
                img_feats=(backbone_features_2,),
                img_pos_embeds=(position_encoding,),
            ),
        )
        features: object = getattr(outputs, "last_hidden_state", None)
        mask: object = getattr(outputs, "attention_mask", None)
        if not isinstance(features, torch.Tensor) or not isinstance(mask, torch.Tensor):
            raise TypeError(f"unexpected geometry encoder output: {type(outputs)}")
        return features, mask.long()
