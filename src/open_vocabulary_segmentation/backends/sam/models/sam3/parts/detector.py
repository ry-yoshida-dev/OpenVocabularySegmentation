from collections.abc import Mapping
from typing import ClassVar, cast

import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.sam3.modeling_sam3 import Sam3ImageSegmentationOutput, Sam3VisionEncoderOutput

from ....parts import SegmenterModule
from ..model_outputs import Sam3ConceptModel, Sam3SegmentationOutput
from .vision import Sam3VisionModule


class Sam3DetectorModule(SegmenterModule):
    """
    Detector of SAM 3 concept segmentation: the image features of a mini-batch and one row of prompt tokens per image
    in, the instance masks, boxes and scores, the presence of the concept and the semantic map out.

    A prompt row is the text tokens of a query, followed by the geometry tokens of its reference boxes, then by those of
    the image: one per box exemplar and the CLS token, which an image without exemplars has too. Rows are padded and
    masked out to the longest; the image and token counts stay dynamic. The part is ``Sam3Model.forward`` itself, given
    the rows as precomputed ``text_embeds`` and no boxes, so the combined prompt is exactly the rows. The detector does
    not read the fourth FPN level nor the position encodings of the first three, so the features are repeated in their
    place.
    """

    FEATURE_NAMES: ClassVar[tuple[str, ...]] = Sam3VisionModule.FEATURE_NAMES
    PROMPT_INPUT_NAMES: ClassVar[tuple[str, ...]] = ("prompt_features", "prompt_mask")
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = (
        "pred_masks",
        "pred_boxes",
        "pred_logits",
        "presence_logits",
        "semantic_seg",
    )
    IMAGE_AXIS: ClassVar[str] = "images"
    TOKEN_AXIS: ClassVar[str] = "tokens"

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
        return (*self.FEATURE_NAMES, *self.PROMPT_INPUT_NAMES)

    @property
    def output_names(self) -> tuple[str, ...]:
        return self.OUTPUT_NAMES

    @property
    def dynamic_axes(self) -> dict[str, dict[int, str]]:
        axes: dict[str, dict[int, str]] = {name: {0: self.IMAGE_AXIS} for name in self.FEATURE_NAMES}
        axes.update({name: {0: self.IMAGE_AXIS, 1: self.TOKEN_AXIS} for name in self.PROMPT_INPUT_NAMES})
        return axes

    @staticmethod
    def model_output(outputs: Mapping[str, torch.Tensor]) -> Sam3ImageSegmentationOutput:
        """
        Wrap the outputs of the part in the output type of ``Sam3Model``, which its post-processing reads.

        Parameters
        ----------
        outputs : Mapping[str, torch.Tensor]
            Outputs of the part by name.

        Returns
        -------
        Sam3ImageSegmentationOutput
            The same tensors as a model output.
        """
        return Sam3ImageSegmentationOutput(
            pred_masks=cast(torch.FloatTensor, outputs["pred_masks"]),
            pred_boxes=cast(torch.FloatTensor, outputs["pred_boxes"]),
            pred_logits=cast(torch.FloatTensor, outputs["pred_logits"]),
            presence_logits=cast(torch.FloatTensor, outputs["presence_logits"]),
            semantic_seg=cast(torch.FloatTensor, outputs["semantic_seg"]),
        )

    def forward(
        self,
        backbone_features_0: torch.Tensor,
        backbone_features_1: torch.Tensor,
        backbone_features_2: torch.Tensor,
        position_encoding: torch.Tensor,
        prompt_features: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Detect and mask the instances of one prompt row per image.

        Parameters
        ----------
        backbone_features_0 : torch.Tensor
            Highest-resolution FPN level, shape (B, D, 4h, 4w).
        backbone_features_1 : torch.Tensor
            Middle FPN level, shape (B, D, 2h, 2w).
        backbone_features_2 : torch.Tensor
            FPN level the encoders attend to, shape (B, D, h, w).
        position_encoding : torch.Tensor
            Position encoding of that level, shape (B, D, h, w).
        prompt_features : torch.Tensor
            Prompt tokens of each image, shape (B, T, D).
        prompt_mask : torch.Tensor
            ``1`` for valid tokens, shape (B, T).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            Mask logits (B, Q, 4h, 4w), normalized XYXY boxes (B, Q, 4), match logits (B, Q), presence logits
            (B, 1) and semantic logits (B, 1, 4h, 4w).

        Raises
        ------
        TypeError
            If the detector leaves an output out.
        """
        features: tuple[torch.Tensor, ...] = (
            backbone_features_0,
            backbone_features_1,
            backbone_features_2,
            backbone_features_2,
        )
        vision: Sam3VisionEncoderOutput = Sam3VisionEncoderOutput(
            fpn_hidden_states=cast(tuple[torch.FloatTensor, ...], features),
            fpn_position_encoding=cast(tuple[torch.FloatTensor, ...], (position_encoding,) * len(features)),
        )
        outputs: Sam3SegmentationOutput = self.model(
            vision_embeds=vision,
            text_embeds=BaseModelOutputWithPooling(pooler_output=cast(torch.FloatTensor, prompt_features)),
            attention_mask=prompt_mask,
        )
        values: tuple[torch.Tensor | None, ...] = (
            outputs.pred_masks,
            outputs.pred_boxes,
            outputs.pred_logits,
            outputs.presence_logits,
            outputs.semantic_seg,
        )
        tensors: list[torch.Tensor] = []
        for name, value in zip(self.OUTPUT_NAMES, values, strict=True):
            if value is None:
                raise TypeError(f"the detector returned no {name}.")
            tensors.append(value)
        return tensors[0], tensors[1], tensors[2], tensors[3], tensors[4]
