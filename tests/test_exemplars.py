import numpy as np
import pytest
import torch
from array_type import BoolArray, FloatArray
from geometry import Box2DFormat, Boxes2D

from open_vocabulary_segmentation import (
    BoxExemplars,
    ImageExemplars,
    ImageSize,
    Prompt,
    SegmentationResult,
)
from open_vocabulary_segmentation.backends.sam.models.sam3 import PromptEncoder
from open_vocabulary_segmentation.backends.sam.models.sam3.prediction_accumulator import (
    Sam3PredictionAccumulator,
)

IMAGE_SIZE: ImageSize = ImageSize(width=100, height=50)


def boxes(xyxy: list[list[float]], box_format: Box2DFormat = Box2DFormat.XYXY) -> Boxes2D[FloatArray]:
    return Boxes2D.register(value=np.array(xyxy, dtype=np.float64), box2d_format=box_format)


def test_box_exemplars_order_positive_boxes_first() -> None:
    exemplars: BoxExemplars = BoxExemplars(
        positive_boxes=boxes([[0, 0, 10, 10]]),
        negative_boxes=boxes([[20, 20, 5, 5]], Box2DFormat.XYWH),
    )
    assert exemplars.xyxy.tolist() == [[0, 0, 10, 10], [20, 20, 25, 25]]
    assert exemplars.is_positive.tolist() == [True, False]
    exemplars.validate_for(IMAGE_SIZE)
    with pytest.raises(ValueError, match="inside the 10x10 image"):
        exemplars.validate_for(ImageSize(width=10, height=10))


def test_invalid_box_exemplars_raise() -> None:
    with pytest.raises(ValueError, match="positive or negative boxes"):
        BoxExemplars()
    with pytest.raises(ValueError, match="positive box to define the class"):
        BoxExemplars(negative_boxes=boxes([[0, 0, 5, 5]]), is_text_ignored=True)
    with pytest.raises(ValueError, match="at least one box"):
        BoxExemplars(positive_boxes=Boxes2D.register(value=np.zeros((0, 4)), box2d_format=Box2DFormat.XYXY))


def test_image_exemplars_are_keyed_by_stripped_class_names() -> None:
    exemplars: BoxExemplars = BoxExemplars(positive_boxes=boxes([[0, 0, 5, 5]]))
    image_exemplars: ImageExemplars = ImageExemplars({" car ": exemplars})
    assert image_exemplars.of_class("car") is exemplars
    assert image_exemplars.of_class("dog") is None
    image_exemplars.validate_for(Prompt.from_class_names(("car",)), IMAGE_SIZE)
    with pytest.raises(KeyError, match="'car' is not a class"):
        image_exemplars.validate_for(Prompt.from_class_names(("dog",)), IMAGE_SIZE)
    with pytest.raises(ValueError, match="unique"):
        ImageExemplars({"car": exemplars, " car": exemplars})
    with pytest.raises(ValueError, match="at least one class"):
        ImageExemplars({})


def test_box_inputs_are_normalized_cxcywh_with_labels() -> None:
    exemplars: BoxExemplars = BoxExemplars(
        positive_boxes=boxes([[0, 0, 50, 50]]), negative_boxes=boxes([[50, 0, 100, 50]])
    )
    inputs = PromptEncoder.box_inputs(exemplars, IMAGE_SIZE)
    assert inputs["boxes"].tolist() == [[[0.25, 0.5, 0.5, 1.0], [0.75, 0.5, 0.5, 1.0]]]
    assert inputs["boxes"].dtype == torch.float32
    assert inputs["box_labels"].tolist() == [[1, 0]]


def test_sam3_prediction_accumulator_merges_query_runs() -> None:
    prompt: Prompt = Prompt.from_texts({"car": ("car", "suv"), "dog": ("dog",)})
    accumulator: Sam3PredictionAccumulator = Sam3PredictionAccumulator.start(
        prompt, [IMAGE_SIZE], is_semantic_requested=True
    )
    masks: BoolArray = np.zeros((1, 50, 100), dtype=np.bool_)
    masks[0, :10, :10] = True
    accumulator.add_instances(0, masks, np.array([0.8]), np.array([1]))
    accumulator.add_instances(0, np.zeros((0, 50, 100), dtype=np.bool_), np.zeros(0), np.zeros(0, dtype=np.int64))
    accumulator.add_semantic(0, 0, np.full((50, 100), 0.2, dtype=np.float32))
    accumulator.add_semantic(0, 0, np.full((50, 100), 0.6, dtype=np.float32))
    instances: SegmentationResult = accumulator.instances[0]
    assert instances.class_names == ("car", "dog")
    assert instances.query_ids.tolist() == [1]
    probabilities = accumulator.semantics[0].class_probabilities
    assert float(probabilities[0, 0, 0]) == pytest.approx(0.6)
    assert float(probabilities[1, 0, 0]) == pytest.approx(0.0)
    plain: Sam3PredictionAccumulator = Sam3PredictionAccumulator.start(
        prompt, [IMAGE_SIZE], is_semantic_requested=False
    )
    assert len(plain.instances[0]) == 0
    with pytest.raises(ValueError, match="not requested"):
        plain.add_semantic(0, 0, np.zeros((50, 100), dtype=np.float32))
