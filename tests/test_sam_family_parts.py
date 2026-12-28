from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import torch
from image_container import BinaryImage
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from PIL import Image
from transformers import (
    BatchFeature,
    EdgeTamModel,
    Sam2ImageProcessor,
    Sam2Model,
    Sam3TrackerModel,
    SamImageProcessor,
    SamModel,
)

from open_vocabulary_segmentation import (
    MaskOutput,
    ObjectAppearance,
    ObjectPrompt,
    ObjectSegmentationResult,
    PromptableBackend,
    PromptableSegmenter,
    PromptableSegmenterSettings,
    load_promptable_segmenter,
)
from open_vocabulary_segmentation.backends.sam.mask_decoder import AppearanceGuidance
from open_vocabulary_segmentation.prompt import MaskLogits
from open_vocabulary_segmentation.results import EncodedImage

BACKENDS: list[PromptableBackend] = [
    PromptableBackend.SAM,
    PromptableBackend.SAM2,
    PromptableBackend.EDGETAM,
    PromptableBackend.SAM3,
]
POSITIVE: int = 1
NEGATIVE: int = 0
# Relative tolerance: a prompt moves the logits of the random tiny models by a few percent of their magnitude.
TOLERANCE: float = 1e-5


@dataclass(frozen=True)
class ReferencePrompts:
    """Prompts in the model input as ``transformers`` models take them; None leaves an input out."""

    points: list[list[list[float]]] | None = None
    labels: list[list[int]] | None = None
    boxes: list[list[float]] | None = None
    mask: np.ndarray | None = None
    appearances: list[ObjectAppearance] = field(default_factory=list)


def square_image(size: int) -> Image.Image:
    """Image filling the model input exactly, so pixel coordinates are model input coordinates."""
    random: np.random.Generator = np.random.default_rng(size)
    return Image.fromarray(random.integers(0, 256, (size, size, 3), dtype=np.uint8))


def input_size_of(backend: PromptableBackend) -> int:
    return 56 if backend is PromptableBackend.SAM3 else 64


def build_segmenter(checkpoint: Path, backend: PromptableBackend) -> PromptableSegmenter:
    return load_promptable_segmenter(
        PromptableSegmenterSettings(
            backend=backend, weights=WeightsSettings(name=str(checkpoint)), execution=RuntimeSettings(device=Device.CPU)
        )
    )


def load_model(checkpoint: Path, backend: PromptableBackend) -> SamModel | Sam2Model | EdgeTamModel | Sam3TrackerModel:
    match backend:
        case PromptableBackend.SAM:
            return SamModel.from_pretrained(checkpoint)
        case PromptableBackend.SAM2:
            return Sam2Model.from_pretrained(checkpoint)
        case PromptableBackend.EDGETAM:
            return EdgeTamModel.from_pretrained(checkpoint)
        case _:
            return Sam3TrackerModel.from_pretrained(checkpoint)


def reference_decode(
    checkpoint: Path, backend: PromptableBackend, image: Image.Image, prompts: ReferencePrompts, is_multimask: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Low-resolution logits (N, K, h, w) and IoU (N, K) of the ``transformers`` model called with optional inputs."""
    model: SamModel | Sam2Model | EdgeTamModel | Sam3TrackerModel = load_model(checkpoint, backend)
    image_processor: SamImageProcessor | Sam2ImageProcessor = (
        SamImageProcessor.from_pretrained(checkpoint)
        if backend is PromptableBackend.SAM
        else Sam2ImageProcessor.from_pretrained(checkpoint)
    )
    pixels: BatchFeature = image_processor(images=[image], return_tensors="pt")
    with torch.no_grad():
        embeddings: torch.Tensor | list[torch.Tensor] = model.get_image_embeddings(pixels["pixel_values"])
        main_embedding: torch.Tensor = embeddings if isinstance(embeddings, torch.Tensor) else embeddings[-1]
        attention_similarity: torch.Tensor | None = None
        target_embedding: torch.Tensor | None = None
        if prompts.appearances:
            guidance: AppearanceGuidance = AppearanceGuidance.build(prompts.appearances, main_embedding)
            attention_similarity, target_embedding = guidance.attention_similarity, guidance.target_embedding
        outputs = model(
            image_embeddings=embeddings,
            input_points=None if prompts.points is None else torch.tensor([prompts.points]),
            input_labels=None if prompts.labels is None else torch.tensor([prompts.labels]),
            input_boxes=None if prompts.boxes is None else torch.tensor([prompts.boxes]),
            input_masks=None if prompts.mask is None else torch.from_numpy(prompts.mask)[None, None],
            multimask_output=is_multimask,
            attention_similarity=attention_similarity,
            target_embedding=target_embedding,
        )
    return outputs.pred_masks[0].numpy(), outputs.iou_scores[0].numpy()


def of_mask(mask_logits: MaskLogits | None) -> MaskLogits:
    assert mask_logits is not None, "SAM-family segmenters return the logits of every mask"
    return mask_logits


def decoded(result: ObjectSegmentationResult, masks_per_prompt: int) -> tuple[np.ndarray, np.ndarray]:
    logits: np.ndarray = np.stack([of_mask(mask_logits).logits for mask_logits in result.mask_logits])
    return (
        logits.reshape(-1, masks_per_prompt, *logits.shape[1:]),
        result.scores.reshape(-1, masks_per_prompt),
    )


def assert_matches_reference(
    checkpoint: Path,
    backend: PromptableBackend,
    segmenter: PromptableSegmenter,
    encoding: EncodedImage,
    prompts: list[ObjectPrompt],
    reference: ReferencePrompts,
) -> None:
    image: Image.Image = square_image(input_size_of(backend))
    for mask_output, is_multimask, masks_per_prompt in (
        (MaskOutput.SINGLE, False, 1),
        (MaskOutput.ALL_CANDIDATES, True, 3),
    ):
        logits, scores = decoded(segmenter.segment(encoding, prompts, mask_output), masks_per_prompt)
        expected_logits, expected_scores = reference_decode(checkpoint, backend, image, reference, is_multimask)
        assert_close(logits, expected_logits)
        np.testing.assert_allclose(scores, np.clip(expected_scores, 0.0, 1.0), atol=TOLERANCE)


def assert_close(values: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(values, expected, rtol=TOLERANCE, atol=TOLERANCE * float(np.abs(expected).max()))


def is_close(values: np.ndarray, expected: np.ndarray) -> bool:
    return bool(np.allclose(values, expected, rtol=TOLERANCE, atol=TOLERANCE * float(np.abs(expected).max())))


@pytest.fixture(scope="module", params=BACKENDS, ids=[backend.value for backend in BACKENDS])
def backend(request: pytest.FixtureRequest) -> PromptableBackend:
    value: object = request.param
    assert isinstance(value, PromptableBackend)
    return value


def test_points_boxes_and_both_decode_as_the_transformers_model(
    sam_checkpoints: dict[PromptableBackend, Path], backend: PromptableBackend
) -> None:
    checkpoint: Path = sam_checkpoints[backend]
    segmenter: PromptableSegmenter = build_segmenter(checkpoint, backend)
    encoding: EncodedImage = segmenter.encode(square_image(input_size_of(backend)))
    positives: list[tuple[float, float]] = [(10.0, 12.0), (40.0, 40.0)]
    negatives: list[tuple[float, float]] = [(30.0, 20.0), (5.0, 50.0)]
    xyxy: list[tuple[float, float, float, float]] = [(4.0, 6.0, 30.0, 40.0), (20.0, 10.0, 50.0, 30.0)]
    points: list[list[list[float]]] = [[list(p), list(n)] for p, n in zip(positives, negatives, strict=True)]
    labels: list[list[int]] = [[POSITIVE, NEGATIVE], [POSITIVE, NEGATIVE]]
    boxes: list[list[float]] = [list(box) for box in xyxy]
    point_prompts: list[ObjectPrompt] = [
        ObjectPrompt.from_coordinates(positive_points=[p], negative_points=[n])
        for p, n in zip(positives, negatives, strict=True)
    ]
    box_prompts: list[ObjectPrompt] = [ObjectPrompt.from_coordinates(box_xyxy=box) for box in xyxy]
    both: list[ObjectPrompt] = [
        ObjectPrompt.from_coordinates(positive_points=[p], negative_points=[n], box_xyxy=box)
        for p, n, box in zip(positives, negatives, xyxy, strict=True)
    ]
    single_point: list[ObjectPrompt] = [ObjectPrompt.from_coordinates(positive_points=[(10.0, 12.0)])]
    cases: list[tuple[list[ObjectPrompt], ReferencePrompts]] = [
        (point_prompts, ReferencePrompts(points=points, labels=labels)),
        (box_prompts, ReferencePrompts(boxes=boxes)),
        (both, ReferencePrompts(points=points, labels=labels, boxes=boxes)),
        (single_point, ReferencePrompts(points=[[[10.0, 12.0]]], labels=[[POSITIVE]])),
    ]
    for prompts, reference in cases:
        assert_matches_reference(checkpoint, backend, segmenter, encoding, prompts, reference)
    other_point: ReferencePrompts = ReferencePrompts(points=[[[40.0, 50.0]]], labels=[[POSITIVE]])
    other_logits, _ = reference_decode(checkpoint, backend, square_image(input_size_of(backend)), other_point, True)
    logits, _ = decoded(segmenter.segment(encoding, single_point, MaskOutput.ALL_CANDIDATES), 3)
    assert not is_close(logits, other_logits), "the tolerance must tell prompts apart"


def test_masks_and_appearances_decode_as_the_transformers_model(
    sam_checkpoints: dict[PromptableBackend, Path], backend: PromptableBackend
) -> None:
    checkpoint: Path = sam_checkpoints[backend]
    segmenter: PromptableSegmenter = build_segmenter(checkpoint, backend)
    size: int = input_size_of(backend)
    encoding: EncodedImage = segmenter.encode(square_image(size))
    first: ObjectSegmentationResult = segmenter.segment(
        encoding, [ObjectPrompt.from_coordinates(positive_points=[(20.0, 20.0)])], MaskOutput.SINGLE
    )
    refinement: MaskLogits = of_mask(first.mask_logits[0])
    refined: list[ObjectPrompt] = [ObjectPrompt.from_coordinates(positive_points=[(20.0, 20.0)], mask=refinement)]
    assert_matches_reference(
        checkpoint,
        backend,
        segmenter,
        encoding,
        refined,
        ReferencePrompts(points=[[[20.0, 20.0]]], labels=[[POSITIVE]], mask=refinement.logits),
    )
    region: np.ndarray = np.zeros((size, size), dtype=np.bool_)
    region[8:30, 10:40] = True
    appearance: ObjectAppearance = segmenter.learn_appearance(encoding, BinaryImage(value=region))
    guided: list[ObjectPrompt] = [
        ObjectPrompt.from_coordinates(positive_points=[(15.0, 15.0)], appearance=appearance),
        ObjectPrompt.from_coordinates(positive_points=[(35.0, 25.0)], appearance=appearance),
    ]
    assert_matches_reference(
        checkpoint,
        backend,
        segmenter,
        encoding,
        guided,
        ReferencePrompts(
            points=[[[15.0, 15.0]], [[35.0, 25.0]]], labels=[[POSITIVE], [POSITIVE]], appearances=[appearance] * 2
        ),
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("size", [(1000, 2), (2, 1000), (129, 1), (128, 1)])
def test_very_elongated_images_are_segmented_at_their_size(
    sam_checkpoints: dict[PromptableBackend, Path], backend: PromptableBackend, size: tuple[int, int]
) -> None:
    width, height = size
    image: Image.Image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8))
    result: ObjectSegmentationResult = build_segmenter(sam_checkpoints[backend], backend).segment(
        image, [ObjectPrompt.from_coordinates(box_xyxy=(0, 0, width, height))]
    )
    assert result.masks.shape == (1, height, width)
