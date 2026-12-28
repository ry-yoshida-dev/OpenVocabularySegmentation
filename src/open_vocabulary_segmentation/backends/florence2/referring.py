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
from .engine import Florence2Engine


@dataclass(eq=False)
class Florence2ReferringSegmenter(OpenVocabularySegmenter):
    """
    Florence-2 referring expression segmenter: each text query names one object, e.g. ``"the dog on the left"``.

    ``<REFERRING_EXPRESSION_SEGMENTATION>`` writes the polygons of the referred object in a single generation per
    query over the mini-batch, so it is about twice as fast as ``Florence2Segmenter`` but returns at most one
    instance per query. The model gives no score: every instance has the confidence ``SEGMENTATION_CONFIDENCE``, and
    a query whose polygons enclose no pixel yields no instance.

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

    BACKENDS: ClassVar[frozenset[SegmenterBackend]] = frozenset({SegmenterBackend.FLORENCE2_REFERRING})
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
        referred_masks: list[list[BoolArray]] = self.engine.segment_referred(
            image_features, prompt.query_texts, image_sizes
        )
        query_count: int = len(prompt.queries)
        return [
            SegmentationResult.from_masks(
                masks=np.stack(masks),
                confidences=np.full(query_count, self.SEGMENTATION_CONFIDENCE, dtype=np.float64),
                query_ids=np.arange(query_count, dtype=np.int64),
                prompt=prompt,
                image_size=image_size,
            )
            for masks, image_size in zip(referred_masks, image_sizes, strict=True)
        ]
