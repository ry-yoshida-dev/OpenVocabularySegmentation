from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from array_type import BoolArray
from image_tools import ImageSize
from open_vocabulary_detector import Prompt, PromptKind
from PIL import Image

from ...backends import SegmenterBackend
from ...prompt import ImageExemplars
from ...results import SegmentationResult
from ..segmenter import OpenVocabularySegmenter
from .detected_region import DetectedRegion
from .engine import Florence2Engine


@dataclass(eq=False)
class Florence2Segmenter(OpenVocabularySegmenter):
    """
    Florence-2 open-vocabulary instance segmenter.

    Instances are found in two steps with one model: ``<OPEN_VOCABULARY_DETECTION>`` writes the boxes of every
    instance of a text query (one generation per query over the mini-batch), then ``<REGION_TO_SEGMENTATION>``
    writes the polygon of each box. Images are encoded once per mini-batch for both steps. The model gives no
    score, so every instance has the confidence ``SEGMENTATION_CONFIDENCE``; a box whose polygon encloses no pixel is
    dropped.

    Attributes
    ----------
    settings : SegmenterSettings
        Batching and thresholds; device and precision are those of ``engine``.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    engine : Florence2Engine
        Florence-2 model and its processor.

    Raises
    ------
    ValueError
        If the settings are for another backend.
    """

    BACKENDS: ClassVar[frozenset[SegmenterBackend]] = frozenset({SegmenterBackend.FLORENCE2})
    SEGMENTATION_CONFIDENCE: ClassVar[float] = 1.0

    engine: Florence2Engine

    @property
    def supported_prompt_kinds(self) -> frozenset[PromptKind]:
        """
        Query kinds the segmenter accepts.

        Returns
        -------
        frozenset[PromptKind]
            ``TEXT`` only.
        """
        return frozenset({PromptKind.TEXT})

    def _segment_mini_batch(
        self, images: Sequence[Image.Image], prompt: Prompt, exemplars: Sequence[ImageExemplars | None]
    ) -> list[SegmentationResult]:
        image_features: torch.Tensor = self.engine.encode_images(self.engine.preprocess(images))
        image_sizes: list[ImageSize] = [ImageSize.from_image(image) for image in images]
        regions: list[DetectedRegion] = self.engine.detect_regions(image_features, prompt.query_texts)
        region_masks: list[BoolArray] = self.engine.segment_regions(image_features, regions, image_sizes)
        results: list[SegmentationResult] = []
        for image_index, image_size in enumerate(image_sizes):
            region_indices: list[int] = [
                index for index, region in enumerate(regions) if region.image_index == image_index
            ]
            results.append(
                SegmentationResult.from_masks(
                    masks=np.stack([region_masks[index] for index in region_indices])
                    if region_indices
                    else np.zeros((0, image_size.height, image_size.width), dtype=np.bool_),
                    confidences=np.full(len(region_indices), self.SEGMENTATION_CONFIDENCE, dtype=np.float64),
                    query_ids=np.array([regions[index].query_id for index in region_indices], dtype=np.int64),
                    prompt=prompt,
                    image_size=image_size,
                )
            )
        return results
