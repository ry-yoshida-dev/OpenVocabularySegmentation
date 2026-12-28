from collections.abc import Sequence
from typing import ClassVar

import numpy as np
import pytest
from license_kit import License, LicenseCombination
from model_downloader import ModelDownloader, WeightsSettings
from open_vocabulary_detector import DetectionResult, OpenVocabularyDetector
from PIL import Image
from stub_promptable import StubPromptableSegmenter, patch_checkpoint

from open_vocabulary_segmentation import (
    DetectionThresholds,
    DetectorBackend,
    DetectorSettings,
    Device,
    ImageSize,
    Prompt,
    PromptKind,
    RuntimeSettings,
    SegmentationResult,
    SegmenterBackend,
    SegmenterLoader,
    SegmenterSettings,
    TextQuery,
)
from open_vocabulary_segmentation.backends.box_prompted import BoxPromptedSegmenter

IMAGE_BOXES: dict[int, list[list[float]]] = {
    40: [[-10.0, -10.0, 20.0, 20.0], [50.0, 0.0, 60.0, 10.0]],
    100: [[10.0, 10.0, 30.0, 20.0], [50.0, 5.0, 90.0, 45.0]],
    80: [],
    60: [[0.0, 0.0, 6.0, 6.0]],
}
DETECTOR_LICENSE: License = License.APACHE_2_0
STUB_RESOLUTION_ERROR: float = 7.0
IMAGE_CONFIDENCES: dict[int, list[float]] = {40: [0.9, 0.8], 100: [0.9, 0.8], 80: [], 60: [0.7]}
IMAGE_QUERY_IDS: dict[int, list[int]] = {40: [0, 1], 100: [1, 2], 80: [], 60: [0]}


class StubBoxDetector(OpenVocabularyDetector):
    BACKEND: ClassVar[DetectorBackend] = DetectorBackend.OWL_VIT

    def _detect_mini_batch(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        return [
            DetectionResult.from_xyxy(
                xyxy=np.array(IMAGE_BOXES[image.width], dtype=np.float64).reshape(-1, 4),
                confidences=np.array(IMAGE_CONFIDENCES[image.width], dtype=np.float64),
                query_ids=np.array(IMAGE_QUERY_IDS[image.width], dtype=np.int64),
                prompt=prompt,
                image_size=ImageSize.from_image(image),
            )
            for image in images
        ]


def load_stub_detector(settings: DetectorSettings, model_downloader: ModelDownloader | None = None) -> StubBoxDetector:
    return StubBoxDetector(settings, DETECTOR_LICENSE)


def stub_mask_segmenter_of(segmenter: BoxPromptedSegmenter) -> StubPromptableSegmenter:
    assert isinstance(segmenter.mask_segmenter, StubPromptableSegmenter)
    return segmenter.mask_segmenter


@pytest.fixture
def segmenter() -> BoxPromptedSegmenter:
    settings: SegmenterSettings = build_settings()
    assert settings.box_detector is not None
    return BoxPromptedSegmenter(
        settings=settings,
        box_detector=StubBoxDetector(settings.box_detector, DETECTOR_LICENSE),
        mask_segmenter=StubPromptableSegmenter(settings.promptable_settings()),
    )


def build_settings() -> SegmenterSettings:
    return SegmenterSettings(
        backend=SegmenterBackend.SAM2,
        weights=WeightsSettings(name="stub"),
        thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
        box_detector=DetectorSettings(
            backend=DetectorBackend.OWL_VIT,
            weights=WeightsSettings(name="stub"),
            thresholds=DetectionThresholds(confidence_threshold=0.1, nms_iou_threshold=None),
            execution=RuntimeSettings(device=Device.CPU),
        ),
        execution=RuntimeSettings(device=Device.CPU, batch_size=3),
    )


def test_boxes_become_masks_with_detector_confidences_and_queries(segmenter: BoxPromptedSegmenter) -> None:
    prompt: Prompt = Prompt.from_texts({"car": ("car", "suv"), "dog": ("dog",)})
    images: list[Image.Image] = [Image.new("RGB", (width, 50)) for width in (100, 80, 60)]
    results: list[SegmentationResult] = segmenter.segment_images(images, prompt)
    assert np.abs(results[0].xyxy - np.array(IMAGE_BOXES[100])).max() <= STUB_RESOLUTION_ERROR
    assert results[0].confidences.tolist() == pytest.approx([0.9, 0.8])
    assert [segmentation.matched_query for segmentation in results[0]] == [TextQuery("suv"), TextQuery("dog")]
    assert len(results[1]) == 0
    assert np.abs(results[2].xyxy - np.array(IMAGE_BOXES[60])).max() <= STUB_RESOLUTION_ERROR
    assert results[2].class_names == ("car", "dog")


def test_images_without_boxes_skip_the_model_and_boxes_share_a_pass(segmenter: BoxPromptedSegmenter) -> None:
    images: list[Image.Image] = [Image.new("RGB", (width, 50)) for width in (100, 80, 60)]
    segmenter.segment_images(images, Prompt.from_class_names(("car", "suv", "dog")))
    assert stub_mask_segmenter_of(segmenter).embedded_batch_sizes == [2]
    assert stub_mask_segmenter_of(segmenter).decoded_prompt_counts == [2, 1]
    assert stub_mask_segmenter_of(segmenter).multimask_flags == [False, False]


def test_mini_batch_without_boxes_runs_no_model(segmenter: BoxPromptedSegmenter) -> None:
    results: list[SegmentationResult] = segmenter.segment_images(
        [Image.new("RGB", (80, 50))], Prompt.from_class_names(("car",))
    )
    assert len(results[0]) == 0
    assert stub_mask_segmenter_of(segmenter).embedded_batch_sizes == []


def test_query_kinds_follow_the_box_detector(segmenter: BoxPromptedSegmenter, mixed_prompt: Prompt) -> None:
    assert segmenter.supported_prompt_kinds == frozenset({PromptKind.TEXT, PromptKind.VISUAL})
    assert isinstance(segmenter.box_detector, StubBoxDetector)
    results: list[SegmentationResult] = segmenter.segment_images([Image.new("RGB", (60, 50))], mixed_prompt)
    assert len(results[0]) == 1


def test_boxes_are_clipped_to_the_image_and_degenerate_boxes_dropped(segmenter: BoxPromptedSegmenter) -> None:
    results: list[SegmentationResult] = segmenter.segment_images(
        [Image.new("RGB", (40, 50))], Prompt.from_class_names(("car", "suv", "dog"))
    )
    assert len(results[0]) == 1
    assert results[0].pixel_xyxy[0, :2].tolist() == [0, 0]


def test_checkpoint_of_another_architecture_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_checkpoint(monkeypatch, "sam_hq")
    monkeypatch.setattr("open_vocabulary_segmentation.segmenter_loader.load_detector", load_stub_detector)
    with pytest.raises(ValueError, match="is a 'sam_hq' checkpoint"):
        SegmenterLoader.load(build_settings())


def test_licenses_of_both_models_apply(segmenter: BoxPromptedSegmenter) -> None:
    assert segmenter.license == LicenseCombination(parts=(DETECTOR_LICENSE, License.MIT))
    same: BoxPromptedSegmenter = BoxPromptedSegmenter(
        settings=segmenter.settings,
        box_detector=StubBoxDetector(segmenter.box_detector.settings, License.MIT),
        mask_segmenter=segmenter.mask_segmenter,
    )
    assert same.license is License.MIT
