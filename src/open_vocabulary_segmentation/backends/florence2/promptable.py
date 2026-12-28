from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Self, override

import numpy as np
import torch
from array_type import BoolArray, Float64Array
from image_tools import ImageSize
from PIL import Image

from ...backends import PromptableBackend
from ...loading.checkpoint import Checkpoint
from ...preprocessing import ModelInputPlacement
from ...prompt import MaskOutput, ObjectPrompt
from ...results import EncodedImage, ObjectSegmentationResult
from ...settings import PromptableSegmenterSettings
from ..promptable_segmenter import PromptableSegmenter
from .detected_region import DetectedRegion
from .engine import Florence2Engine


@dataclass(eq=False)
class Florence2PromptableSegmenter(PromptableSegmenter):
    """
    Florence-2 region segmentation of boxes (``<REGION_TO_SEGMENTATION>``).

    Encoding an image runs the vision encoder; each box is then a beam search writing the polygon of the object in it,
    ``settings.decode_batch_size`` boxes per generation. Florence-2 gives no score and no logits: every mask has the
    score and stability ``GENERATED_SCORE`` and no mask logits. It writes one mask per box, so the ``MaskOutput``
    values choosing among several candidates are refused.

    Attributes
    ----------
    settings : PromptableSegmenterSettings
        Batching, device and precision.
    weights_name : str
        Name of the weights.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    engine : Florence2Engine
        Florence-2 model and its processor.

    Raises
    ------
    ValueError
        If the settings are for another backend.
    """

    BACKEND: ClassVar[PromptableBackend] = PromptableBackend.FLORENCE2
    GENERATED_SCORE: ClassVar[float] = 1.0

    engine: Florence2Engine

    @classmethod
    @override
    def from_checkpoint(cls, settings: PromptableSegmenterSettings, checkpoint: Checkpoint) -> Self:
        """
        Load Florence-2 and run it with PyTorch.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            Batching, device and precision.
        checkpoint : Checkpoint
            Florence-2 checkpoint of ``settings.weights``.

        Returns
        -------
        Self
            Loaded segmenter.

        Raises
        ------
        ValueError
            If the settings are for another backend or the checkpoint is not a Florence-2 checkpoint.
        """
        return cls(
            settings=settings,
            weights_name=checkpoint.name,
            license=checkpoint.license,
            engine=Florence2Engine.from_checkpoint(checkpoint, settings.execution),
        )

    def _encode_mini_batch(self, images: Sequence[Image.Image]) -> list[EncodedImage]:
        pixel_values: torch.Tensor = self.engine.preprocess(images)
        input_size: int = int(pixel_values.shape[-1])
        image_features: torch.Tensor = self.engine.encode_images(pixel_values)
        return [
            EncodedImage(
                features=(image_features[index : index + 1],),
                placement=ModelInputPlacement.stretched(ImageSize.from_image(image), input_size),
                backend=self.BACKEND,
                weights_name=self.weights_name,
            )
            for index, image in enumerate(images)
        ]

    @override
    def _validate_mask_output(self, mask_output: MaskOutput) -> None:
        if mask_output in (MaskOutput.BEST_OF_MULTIPLE, MaskOutput.ALL_CANDIDATES):
            raise ValueError(f"{self.BACKEND} writes one mask per box and has no candidates for {mask_output}.")

    def _segment_encoded(
        self, encoding: EncodedImage, prompts: Sequence[ObjectPrompt], mask_output: MaskOutput
    ) -> ObjectSegmentationResult:
        image_size: ImageSize = encoding.image_size
        if not prompts:
            return ObjectSegmentationResult.empty(prompts, image_size)
        scale: Float64Array = np.array(
            [image_size.width, image_size.height, image_size.width, image_size.height], dtype=np.float64
        )
        regions: list[DetectedRegion] = [
            DetectedRegion(image_index=0, query_id=index, normalized_xyxy=self._xyxy_of(prompt) / scale)
            for index, prompt in enumerate(prompts)
        ]
        masks: list[BoolArray] = self.engine.segment_regions(
            encoding.features[0], regions, [image_size], self.settings.decode_batch_size
        )
        return ObjectSegmentationResult(
            masks=np.stack(masks),
            scores=np.full(len(prompts), self.GENERATED_SCORE, dtype=np.float64),
            stability_scores=np.full(len(prompts), self.GENERATED_SCORE, dtype=np.float64),
            prompt_indices=np.arange(len(prompts), dtype=np.int64),
            prompts=tuple(prompts),
            mask_logits=tuple(None for _ in prompts),
            image_size=image_size,
        )

    @staticmethod
    def _xyxy_of(prompt: ObjectPrompt) -> Float64Array:
        xyxy: Float64Array | None = prompt.xyxy
        if xyxy is None:
            raise ValueError("Florence-2 region segmentation needs a box in every prompt.")
        return xyxy
