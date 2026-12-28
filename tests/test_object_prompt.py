from typing import cast

import numpy as np
import pytest
import torch
from array_type import BoolArray, Float32Array
from geometry import Box2D, Box2DFormat, Points2D
from image_container import BinaryImage

from open_vocabulary_segmentation import (
    ImageSize,
    MaskLogits,
    MaskOutput,
    ObjectAppearance,
    ObjectPrompt,
    PromptableBackend,
    PromptElement,
)
from open_vocabulary_segmentation.backends.sam.mask_decoder import (
    AppearanceGuidance,
    DecodedMasks,
    PointLabel,
    PromptArrays,
)
from open_vocabulary_segmentation.preprocessing import ModelInputPlacement

IMAGE_SIZE: ImageSize = ImageSize(width=40, height=20)
IMAGE_EMBEDDING: torch.Tensor = torch.ones(1, 2, 2, 2)


def test_from_coordinates_builds_points_and_box() -> None:
    prompt: ObjectPrompt = ObjectPrompt.from_coordinates(
        positive_points=[(1, 2), (3, 4)], negative_points=[(5, 6)], box_xyxy=(0, 0, 10, 10)
    )
    assert prompt.point_xy.tolist() == [[1, 2], [3, 4], [5, 6]]
    assert prompt.is_point_positive.tolist() == [True, True, False]
    assert prompt.point_count == 3
    assert prompt.elements == frozenset({PromptElement.POINT, PromptElement.BOX})
    assert prompt.xyxy is not None
    assert prompt.xyxy.tolist() == [0, 0, 10, 10]
    assert not prompt.is_ambiguous


def test_boxes_of_any_format_are_read_as_xyxy() -> None:
    prompt: ObjectPrompt = ObjectPrompt(
        box=Box2D.register(value=np.array([2.0, 3.0, 4.0, 5.0]), box2d_format=Box2DFormat.XYWH)
    )
    assert prompt.xyxy is not None
    assert prompt.xyxy.tolist() == [2, 3, 6, 8]
    assert prompt.point_xy.shape == (0, 2)


def test_single_point_is_ambiguous() -> None:
    assert ObjectPrompt.from_coordinates(positive_points=[(1, 1)]).is_ambiguous
    assert not ObjectPrompt.from_coordinates(positive_points=[(1, 1)], box_xyxy=(0, 0, 4, 4)).is_ambiguous


def test_invalid_prompts_raise() -> None:
    with pytest.raises(ValueError, match="needs positive points, a box or a mask"):
        ObjectPrompt.from_coordinates(negative_points=[(1, 1)])
    with pytest.raises(ValueError, match="at least one point"):
        ObjectPrompt(positive_points=Points2D(value=np.zeros((0, 2))))
    with pytest.raises(ValueError, match="finite"):
        ObjectPrompt.from_coordinates(positive_points=[(float("nan"), 1.0)])
    with pytest.raises(ValueError, match="x1 must be less than x2"):
        ObjectPrompt.from_coordinates(box_xyxy=(5, 5, 5, 9))


def test_validate_for_checks_points_box_and_mask() -> None:
    ObjectPrompt.from_coordinates(positive_points=[(40, 20)], box_xyxy=(0, 0, 40, 20)).validate_for(IMAGE_SIZE)
    with pytest.raises(ValueError, match="points must lie inside"):
        ObjectPrompt.from_coordinates(positive_points=[(41, 0)]).validate_for(IMAGE_SIZE)
    with pytest.raises(ValueError, match="box must lie inside"):
        ObjectPrompt.from_coordinates(box_xyxy=(-1, 0, 10, 10)).validate_for(IMAGE_SIZE)
    with pytest.raises(ValueError, match="mask must have shape"):
        ObjectPrompt(mask=BinaryImage(value=np.zeros((10, 10), dtype=np.bool_))).validate_for(IMAGE_SIZE)


def test_with_points_and_with_mask_extend_the_prompt() -> None:
    prompt: ObjectPrompt = ObjectPrompt.from_coordinates(positive_points=[(1, 1)], box_xyxy=(0, 0, 9, 9))
    extended: ObjectPrompt = prompt.with_points(negative_points=Points2D(value=np.array([[2.0, 2.0]])))
    assert extended.point_xy.tolist() == [[1, 1], [2, 2]]
    assert extended.box is prompt.box
    mask: BinaryImage = BinaryImage(value=np.zeros((20, 40), dtype=np.bool_))
    assert extended.with_mask(mask).mask is mask
    assert extended.with_mask(None).mask is None


def test_mask_logits_compatibility_and_validation() -> None:
    logits: MaskLogits = MaskLogits(
        logits=np.zeros((4, 4), dtype=np.float64).astype(np.float32),
        backend=PromptableBackend.SAM2,
        weights_name="w",
        image_size=IMAGE_SIZE,
    )
    assert logits.logits.dtype == np.float32
    assert logits.is_compatible_with(PromptableBackend.SAM2, "w", IMAGE_SIZE)
    assert not logits.is_compatible_with(PromptableBackend.SAM2, "other", IMAGE_SIZE)
    assert not logits.is_compatible_with(PromptableBackend.SAM2, "w", ImageSize(width=1, height=1))
    with pytest.raises(ValueError, match="shape"):
        MaskLogits(
            logits=np.zeros(4, dtype=np.float32), backend=PromptableBackend.SAM, weights_name="w", image_size=IMAGE_SIZE
        )
    with pytest.raises(ValueError, match="finite"):
        MaskLogits(
            logits=np.full((2, 2), np.inf, dtype=np.float32),
            backend=PromptableBackend.SAM,
            weights_name="w",
            image_size=IMAGE_SIZE,
        )


def test_padded_frame_maps_prompts_and_masks() -> None:
    placement: ModelInputPlacement = ModelInputPlacement(
        image_size=IMAGE_SIZE, resized_size=ImageSize(width=16, height=8), input_size=16
    )
    assert placement.scale_xy.tolist() == pytest.approx([0.4, 0.4])
    assert placement.to_model_xy(np.array([[10.0, 10.0]]))[0].tolist() == pytest.approx([4.0, 4.0])
    assert placement.to_model_xyxy(np.array([0.0, 0.0, 40.0, 20.0])).tolist() == pytest.approx([0, 0, 16, 8])
    mask: BoolArray = np.ones((20, 40), dtype=np.bool_)
    logits: Float32Array = placement.to_mask_logits(mask, 8)
    assert logits.shape == (8, 8)
    assert float(logits[0, 0]) == pytest.approx(ModelInputPlacement.MASK_PROMPT_LOGIT)
    assert float(logits[7, 0]) == pytest.approx(-ModelInputPlacement.MASK_PROMPT_LOGIT)
    with pytest.raises(ValueError, match="must fit"):
        ModelInputPlacement(image_size=IMAGE_SIZE, resized_size=ImageSize(width=20, height=8), input_size=16)


def test_prompt_shape_decides_ambiguity_and_grouping() -> None:
    point: ObjectPrompt = ObjectPrompt.from_coordinates(positive_points=[(1, 1)])
    assert point.is_ambiguous and point.elements == frozenset({PromptElement.POINT})
    two_points: ObjectPrompt = ObjectPrompt.from_coordinates(positive_points=[(1, 1), (2, 2)])
    assert not two_points.is_ambiguous
    assert (point.point_count, two_points.point_count) == (1, 2)
    masked: ObjectPrompt = ObjectPrompt(mask=BinaryImage(value=np.zeros((20, 40), dtype=np.bool_)))
    assert masked.elements == frozenset({PromptElement.MASK})


POSITIVE: int = PointLabel.POSITIVE
NEGATIVE: int = PointLabel.NEGATIVE
NOT_A_POINT: int = PointLabel.NOT_A_POINT
TOP_LEFT: int = PointLabel.BOX_TOP_LEFT
BOTTOM_RIGHT: int = PointLabel.BOX_BOTTOM_RIGHT


@pytest.mark.parametrize(
    ("is_box_padded", "box_labels"),
    [(False, [TOP_LEFT, BOTTOM_RIGHT]), (True, [TOP_LEFT, BOTTOM_RIGHT, NOT_A_POINT])],
)
def test_prompt_arrays_lay_out_points_box_corners_and_padding(is_box_padded: bool, box_labels: list[int]) -> None:
    placement: ModelInputPlacement = ModelInputPlacement(
        image_size=IMAGE_SIZE, resized_size=ImageSize(width=16, height=8), input_size=16
    )
    prompts: list[ObjectPrompt] = [
        ObjectPrompt.from_coordinates(positive_points=[(10, 10)], negative_points=[(20, 5)], box_xyxy=(0, 0, 40, 20)),
        ObjectPrompt.from_coordinates(positive_points=[(5, 5)], negative_points=[(6, 6)], box_xyxy=(0, 0, 20, 10)),
    ]
    arrays: PromptArrays = PromptArrays.build(prompts, placement, 4, IMAGE_EMBEDDING, is_box_padded)
    assert arrays.labels[0, 0].tolist() == [POSITIVE, NEGATIVE, *box_labels]
    assert arrays.points[0, 1, 2:4].flatten().tolist() == pytest.approx([0, 0, 8, 4])
    assert arrays.points.dtype == np.float32 and arrays.labels.dtype == np.int64
    assert arrays.has_mask.tolist() == [0.0] and not arrays.mask_input.any()
    assert tuple(arrays.attention_similarity.shape) == (2, 1, 1, 4) and not arrays.attention_similarity.any()
    assert tuple(arrays.target_embedding.shape) == (1, 2, 1, 2) and not arrays.target_embedding.any()
    assert list(arrays.inputs) == list(PromptArrays.INPUT_NAMES)
    points_only: PromptArrays = PromptArrays.build(
        [ObjectPrompt.from_coordinates(positive_points=[(10, 10)])], placement, 4, IMAGE_EMBEDDING, is_box_padded
    )
    assert points_only.labels.tolist() == [[[POSITIVE, NOT_A_POINT]]]
    mask_only: PromptArrays = PromptArrays.build(
        [ObjectPrompt(mask=BinaryImage(value=np.ones((20, 40), dtype=np.bool_)))],
        placement,
        4,
        IMAGE_EMBEDDING,
        is_box_padded,
    )
    assert mask_only.labels.tolist() == [[[NOT_A_POINT, NOT_A_POINT]]]
    assert mask_only.has_mask.tolist() == [1.0] and tuple(mask_only.mask_input.shape) == (1, 1, 4, 4)
    box_only: PromptArrays = PromptArrays.build(
        [ObjectPrompt.from_coordinates(box_xyxy=(0, 0, 4, 4))], placement, 4, IMAGE_EMBEDDING, is_box_padded
    )
    assert box_only.labels.tolist() == [[box_labels]]
    with pytest.raises(ValueError, match="same elements and point count"):
        PromptArrays.build(
            [prompts[0], ObjectPrompt.from_coordinates(box_xyxy=(0, 0, 4, 4))], placement, 4, IMAGE_EMBEDDING, False
        )


def test_decoded_masks_keep_the_best_candidate() -> None:
    decoded: DecodedMasks = DecodedMasks(
        low_resolution_logits=torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 2, 2),
        iou_scores=torch.tensor([[0.1, 0.9, 0.2], [0.8, 0.1, 0.3]]),
    )
    best: DecodedMasks = decoded.best()
    assert best.masks_per_prompt == 1
    assert best.iou_scores[:, 0].tolist() == pytest.approx([0.9, 0.8])
    assert torch.equal(best.low_resolution_logits[0, 0], decoded.low_resolution_logits[0, 1])
    with pytest.raises(ValueError, match="iou_scores must have shape"):
        DecodedMasks(low_resolution_logits=torch.zeros(1, 3, 2, 2), iou_scores=torch.zeros(1, 1))


def test_mask_output_chooses_the_head() -> None:
    assert MaskOutput.AUTO.is_multimask(is_ambiguous=True)
    assert not MaskOutput.AUTO.is_multimask(is_ambiguous=False)
    assert not MaskOutput.SINGLE.is_multimask(is_ambiguous=True)
    assert MaskOutput.BEST_OF_MULTIPLE.is_multimask(is_ambiguous=False)
    assert MaskOutput.ALL_CANDIDATES.is_every_candidate_kept
    assert not MaskOutput.BEST_OF_MULTIPLE.is_every_candidate_kept


def build_appearance(embedding: list[float]) -> ObjectAppearance:
    return ObjectAppearance(
        embedding=np.array(embedding, dtype=np.float32), backend=PromptableBackend.SAM2, weights_name="stub"
    )


def test_appearances_are_validated_and_kept_by_refinements() -> None:
    with pytest.raises(ValueError, match="shape"):
        ObjectAppearance(embedding=np.zeros((2, 2), dtype=np.float32), backend=PromptableBackend.SAM, weights_name="a")
    with pytest.raises(ValueError, match="finite"):
        build_appearance([np.nan, 1.0])
    appearance: ObjectAppearance = build_appearance([1.0, 0.0])
    assert appearance.is_compatible_with(PromptableBackend.SAM2, "stub")
    assert not appearance.is_compatible_with(PromptableBackend.SAM2, "other")
    assert not appearance.is_compatible_with(PromptableBackend.SAM, "stub")
    prompt: ObjectPrompt = ObjectPrompt.from_coordinates(positive_points=[(1, 1)], appearance=appearance)
    assert prompt.elements == frozenset({PromptElement.POINT, PromptElement.APPEARANCE})
    assert prompt.is_ambiguous
    refined: ObjectPrompt = prompt.with_points(negative_points=Points2D(value=np.array([[2.0, 2.0]])))
    assert refined.appearance is appearance
    assert refined.with_mask(None).appearance is appearance
    with pytest.raises(ValueError, match="positive points, a box or a mask"):
        ObjectPrompt(appearance=appearance)


def test_appearance_guidance_follows_persam() -> None:
    image_embedding: torch.Tensor = torch.zeros(1, 2, 2, 2)
    image_embedding[0, 0] = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    image_embedding[0, 1] = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    guidance: AppearanceGuidance = AppearanceGuidance.build(
        [build_appearance([2.0, 0.0]), build_appearance([0.0, 1.0])], image_embedding
    )
    half: float = float(np.sqrt(0.5))
    assert guidance.similarity[0].flatten().tolist() == pytest.approx([1.0, half, 0.0, 0.0])
    assert guidance.similarity[1].flatten().tolist() == pytest.approx([0.0, half, 1.0, 0.0])
    attention_similarity: torch.Tensor = guidance.attention_similarity
    assert tuple(attention_similarity.shape) == (2, 1, 1, 4)
    flat: torch.Tensor = guidance.similarity[0].flatten()
    expected: torch.Tensor = ((flat - flat.mean()) / flat.std()).sigmoid()
    assert attention_similarity[0, 0, 0].tolist() == pytest.approx(cast(list[float], expected.tolist()))
    assert guidance.target_embedding.tolist() == [[[[2.0, 0.0]], [[0.0, 1.0]]]]
    with pytest.raises(ValueError, match="2 channels"):
        AppearanceGuidance.build([build_appearance([1.0, 0.0, 0.0])], image_embedding)
    with pytest.raises(ValueError, match="at least one appearance"):
        AppearanceGuidance.build([], image_embedding)


def test_prompt_arrays_carry_the_guidance_of_appearances() -> None:
    placement: ModelInputPlacement = ModelInputPlacement(
        image_size=IMAGE_SIZE, resized_size=ImageSize(width=16, height=16), input_size=16
    )
    prompts: list[ObjectPrompt] = [
        ObjectPrompt.from_coordinates(positive_points=[(1, 1)], appearance=build_appearance([1.0, 0.0])),
        ObjectPrompt.from_coordinates(positive_points=[(2, 2)], appearance=build_appearance([0.0, 1.0])),
    ]
    arrays: PromptArrays = PromptArrays.build(prompts, placement, 8, IMAGE_EMBEDDING, True)
    assert tuple(arrays.attention_similarity.shape) == (2, 1, 1, 4) and arrays.attention_similarity.any()
    assert arrays.target_embedding[0, :, 0].tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_mask_coverage_keeps_the_covered_area() -> None:
    placement: ModelInputPlacement = ModelInputPlacement(
        image_size=IMAGE_SIZE, resized_size=ImageSize(width=16, height=8), input_size=16
    )
    mask: BoolArray = np.zeros((20, 40), dtype=np.bool_)
    mask[:, :20] = True
    coverage: Float32Array = placement.to_mask_coverage(mask, 2)
    assert float(coverage.sum()) == pytest.approx(1.0)
    assert int(coverage.argmax()) == 0
    assert bool(((coverage >= 0.0) & (coverage <= 1.0)).all())
    assert placement.to_mask_logits(mask, 2).flatten().tolist() == pytest.approx(
        (coverage.flatten() * 20.0 - 10.0).tolist()
    )
