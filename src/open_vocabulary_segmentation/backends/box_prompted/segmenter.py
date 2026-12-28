from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from geometry import Box2D, Box2DFormat
from image_tools import ImageSize
from license_kit import LicenseCombination, LicenseExpression
from open_vocabulary_detector import (
    DetectionResult,
    OpenVocabularyDetector,
    Prompt,
    PromptKind,
)
from PIL import Image

from ...backends import SegmenterBackend
from ...exemplars import ImageExemplars
from ...object_prompt import ObjectPrompt
from ...promptable import EncodedImage, MaskOutput, PromptableSegmenter
from ...results import ObjectSegmentationResult, SegmentationResult
from ...segmenter import OpenVocabularySegmenter


@dataclass(eq=False)
class BoxPromptedSegmenter(OpenVocabularySegmenter):
    """
    Open-vocabulary segmenter masking the boxes of an open-vocabulary detector with a promptable model
    (Grounded-SAM style).

    The box detector finds the instances of the prompt, so the accepted query
    kinds, the confidences and the matched queries are those of the detector; its thresholds and NMS select the
    boxes. Boxes are clipped to the image, the images with at least one box are encoded together by the promptable
    segmenter of the backend, and every box becomes one mask of the single-mask head. Images without boxes skip the
    segmentation model.

    The segmenter works under the licenses of both models at once.

    Attributes
    ----------
    settings : SegmenterSettings
        Settings the detector and segmenter were loaded from, with the batch size and thresholds.
    license : LicenseExpression
        Licenses of both models; not a parameter.
    box_detector : OpenVocabularyDetector
        Detector finding the boxes to mask.
    mask_segmenter : PromptableSegmenter
        Promptable segmenter masking the boxes, also usable for interactive prompts on the same weights.

    Raises
    ------
    ValueError
        If the settings are for another backend.
    """

    BACKENDS: ClassVar[frozenset[SegmenterBackend]] = frozenset(
        backend for backend in SegmenterBackend if backend.is_box_prompted
    )

    license: LicenseExpression = field(init=False)
    box_detector: OpenVocabularyDetector
    mask_segmenter: PromptableSegmenter

    def __post_init__(self) -> None:
        super().__post_init__()
        detector: LicenseExpression = self.box_detector.license
        segmenter: LicenseExpression = self.mask_segmenter.license
        # A combination may not repeat a license.
        self.license = detector if detector == segmenter else LicenseCombination(parts=(detector, segmenter))

    @property
    def supported_prompt_kinds(self) -> frozenset[PromptKind]:
        """
        Query kinds the box detector accepts.

        Returns
        -------
        frozenset[PromptKind]
            Kinds supported by the box detector.
        """
        return self.box_detector.supported_prompt_kinds

    def _segment_mini_batch(
        self, images: Sequence[Image.Image], prompt: Prompt, exemplars: Sequence[ImageExemplars | None]
    ) -> list[SegmentationResult]:
        detections: list[DetectionResult] = self.box_detector.detect_images(images, prompt)
        prompted_indices: list[int] = [index for index, detection in enumerate(detections) if len(detection)]
        encodings: dict[int, EncodedImage] = dict(
            zip(
                prompted_indices,
                self.mask_segmenter.encode_images([images[index] for index in prompted_indices]),
                strict=True,
            )
        )
        results: list[SegmentationResult] = []
        for index, (image, detection) in enumerate(zip(images, detections, strict=True)):
            image_size: ImageSize = ImageSize.from_image(image)
            encoding: EncodedImage | None = encodings.get(index)
            masks: BoolArray = (
                np.zeros((0, image_size.height, image_size.width), dtype=np.bool_)
                if encoding is None
                else self._mask_boxes(encoding, detection.xyxy)
            )
            results.append(
                SegmentationResult.from_masks(
                    masks=masks,
                    confidences=detection.confidences,
                    query_ids=detection.query_ids,
                    prompt=prompt,
                    image_size=image_size,
                )
            )
        return results

    def _mask_boxes(self, encoding: EncodedImage, xyxy: Float64Array) -> BoolArray:
        image_size: ImageSize = encoding.image_size
        clipped: Float64Array = np.clip(
            xyxy, 0.0, np.array([image_size.width, image_size.height, image_size.width, image_size.height])
        )
        is_valid: BoolArray = (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
        masks: BoolArray = np.zeros((len(clipped), image_size.height, image_size.width), dtype=np.bool_)
        valid_indices: Int64Array = np.flatnonzero(is_valid).astype(np.int64)
        if not len(valid_indices):
            return masks
        prompts: list[ObjectPrompt] = [
            ObjectPrompt(box=Box2D.register(value=clipped[index], box2d_format=Box2DFormat.XYXY))
            for index in valid_indices.tolist()
        ]
        result: ObjectSegmentationResult = self.mask_segmenter.segment(encoding, prompts, MaskOutput.SINGLE)
        masks[valid_indices] = result.masks
        return masks
