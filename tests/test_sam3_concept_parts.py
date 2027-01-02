import dataclasses
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import FloatArray
from conftest import DECODER_HIDDEN_SIZE, randomized, sam3_vision_config
from geometry import Box2DFormat, Boxes2D
from inference_engine import Device, ModelRuntime, Precision, RuntimeSettings, TorchDevicePlacement
from local_checkpoint import checkpoint_of
from model_downloader import WeightsSettings
from PIL import Image
from recording_runtime import RecordingRuntime
from torch.nn.utils.rnn import pad_sequence
from transformers import BatchEncoding, Sam3LiteTextConfig, Sam3LiteTextModel, Sam3Model, Sam3Processor

from open_vocabulary_segmentation import (
    BoxExemplars,
    DetectionThresholds,
    ImageExemplars,
    ImageSize,
    Prompt,
    SegmentationResult,
    SegmenterBackend,
    SegmenterSettings,
    TextQuery,
    VisualQuery,
    VisualReference,
)
from open_vocabulary_segmentation.backends.sam.models.sam3 import (
    PromptEncoder,
    PromptEncoding,
    Sam3Segmenter,
)
from open_vocabulary_segmentation.backends.sam.models.sam3.parts import (
    ClsTokenEncoder,
    Sam3ConceptParts,
    Sam3DetectorModule,
    Sam3GeometryModule,
)
from open_vocabulary_segmentation.loading.checkpoint import Checkpoint

TOLERANCE: float = 1e-5
# The reference encodes exemplars as one batch and has a masked-out token for images without them, while the parts encode
# one image at a time and pad: the two sum in a different order, so float32 rounding differs slightly more.
PADDED_TOLERANCE: float = 1e-4
IMAGE_SIZES: tuple[tuple[int, int], ...] = ((40, 30), (30, 50), (36, 36))


def noise_image(size: tuple[int, int], seed: int) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def xyxy(values: list[list[float]]) -> Boxes2D[FloatArray]:
    return Boxes2D.register(value=np.array(values, dtype=np.float64), box2d_format=Box2DFormat.XYXY)


@pytest.fixture(scope="module")
def model(sam3_concept_checkpoint: Path) -> Sam3Model:
    loaded: Sam3Model = Sam3Model.from_pretrained(sam3_concept_checkpoint)
    loaded.train(False)
    return loaded


@pytest.fixture(scope="module")
def processor(sam3_concept_checkpoint: Path) -> Sam3Processor:
    return Sam3Processor.from_pretrained(sam3_concept_checkpoint)


@pytest.fixture
def recorded(sam3_concept_checkpoint: Path) -> tuple[Sam3Segmenter, RecordingRuntime]:
    settings: SegmenterSettings = SegmenterSettings(
        backend=SegmenterBackend.SAM3,
        weights=WeightsSettings(name=str(sam3_concept_checkpoint)),
        thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
        execution=RuntimeSettings(device=Device.CPU),
    )
    parts: Sam3ConceptParts[ModelRuntime] = Sam3Segmenter.load_modules(
        checkpoint_of(sam3_concept_checkpoint)
    ).to_runtime(TorchDevicePlacement(Device.CPU, Precision.FLOAT32))
    detector: RecordingRuntime = RecordingRuntime(parts.detector)
    recorded_models: Sam3ConceptParts[ModelRuntime] = Sam3ConceptParts(
        vision=parts.vision, text=parts.text, geometry=parts.geometry, detector=detector
    )
    checkpoint: Checkpoint = checkpoint_of(sam3_concept_checkpoint)
    return Sam3Segmenter(
        settings=settings,
        license=checkpoint.license,
        processor=checkpoint.load_processor(Sam3Processor),
        parts=recorded_models,
    ), detector


def text_inputs(processor: Sam3Processor, text: str, count: int) -> BatchEncoding:
    tokens: BatchEncoding = processor.tokenizer(
        [text] * count, return_tensors="pt", padding="max_length", max_length=PromptEncoder.TEXT_TOKEN_COUNT
    )
    return tokens


def padded_box_inputs(
    exemplars: Sequence[BoxExemplars], images: Sequence[Image.Image]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Boxes and labels of several images as one batch, which only the reference model reads."""
    inputs: list[dict[str, torch.Tensor]] = [
        PromptEncoder.box_inputs(boxes, ImageSize.from_image(image))
        for boxes, image in zip(exemplars, images, strict=True)
    ]
    boxes: torch.Tensor = pad_sequence([entry["boxes"][0] for entry in inputs], batch_first=True)
    labels: torch.Tensor = pad_sequence(
        [entry["box_labels"][0] for entry in inputs],
        batch_first=True,
        padding_value=Sam3GeometryModule.PADDING_LABEL,
    )
    return boxes, labels


def no_box_inputs(count: int) -> dict[str, torch.Tensor]:
    """
    One ignored box per image, the only way ``Sam3Model.forward`` runs its geometry encoder without boxes; its token is
    masked out, so the prompt gets the CLS token as in Meta's code.
    """
    return {
        "input_boxes": torch.zeros(count, 1, 4),
        "input_boxes_labels": torch.full((count, 1), Sam3GeometryModule.PADDING_LABEL),
    }


def assert_same_outputs(outputs: Mapping[str, torch.Tensor], expected: object, tolerance: float = TOLERANCE) -> None:
    for name in Sam3DetectorModule.OUTPUT_NAMES:
        reference: object = getattr(expected, name)
        assert isinstance(reference, torch.Tensor)
        torch.testing.assert_close(outputs[name], reference, atol=tolerance, rtol=tolerance)


def tiny_lite_text_model() -> Sam3LiteTextModel:
    """SAM 3-LiteText with the tiny vision and geometry encoders of the other tests."""
    layers: dict[str, object] = {
        "hidden_size": DECODER_HIDDEN_SIZE,
        "num_attention_heads": 2,
        "intermediate_size": 64,
        "num_layers": 1,
    }
    text_config: dict[str, object] = {
        "vocab_size": 8,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "projection_dim": 32,
    }
    config: Sam3LiteTextConfig = Sam3LiteTextConfig.from_dict(
        {
            "vision_config": sam3_vision_config(),
            "text_config": text_config,
            "geometry_encoder_config": layers,
            "detr_encoder_config": layers,
            "detr_decoder_config": {**layers, "num_queries": 8},
            "mask_decoder_config": {"hidden_size": DECODER_HIDDEN_SIZE, "num_attention_heads": 2},
        }
    )
    return randomized(Sam3LiteTextModel(config))


@pytest.mark.parametrize("is_lite_text", [False, True])
def test_the_cls_token_is_that_of_the_geometry_encoder_without_boxes(model: Sam3Model, is_lite_text: bool) -> None:
    detector: Sam3Model | Sam3LiteTextModel = tiny_lite_text_model() if is_lite_text else model
    detector.train(False)
    image_count: int = 2
    generator: torch.Generator = torch.Generator().manual_seed(0)
    features, positions = torch.randn((2, image_count, DECODER_HIDDEN_SIZE, 4, 4), generator=generator).unbind()
    with torch.inference_mode():
        tokens: torch.Tensor = ClsTokenEncoder(detector)(features, positions)
        expected = detector.geometry_encoder(
            box_embeddings=torch.zeros(image_count, 0, 4),
            box_mask=torch.zeros(image_count, 0, dtype=torch.bool),
            box_labels=torch.zeros(image_count, 0, dtype=torch.long),
            img_feats=(features,),
            img_pos_embeds=(positions,),
        )
    assert tuple(tokens.shape) == (image_count, 1, DECODER_HIDDEN_SIZE)
    torch.testing.assert_close(tokens, expected.last_hidden_state, atol=TOLERANCE, rtol=TOLERANCE)
    assert not torch.allclose(tokens[0], tokens[1])


def test_every_prompt_row_ends_with_the_geometry_of_its_image(
    recorded: tuple[Sam3Segmenter, RecordingRuntime],
) -> None:
    segmenter, detector = recorded
    images: list[Image.Image] = [noise_image(size, seed) for seed, size in enumerate(IMAGE_SIZES[:2])]
    reference: VisualReference = VisualReference(image=images[0], boxes=xyxy([[4.0, 6.0, 30.0, 24.0]]))
    prompt: Prompt = Prompt({"car": (TextQuery("car"), VisualQuery((reference,)))})
    segmenter.segment_images(images, prompt)
    features: dict[str, torch.Tensor] = PromptEncoder(segmenter.parts, segmenter.processor).encode_images(images)
    assert len(detector.calls) == 2
    reference_token_count: int = 2
    text_token_counts: list[int] = [
        int(text_inputs(segmenter.processor, text, 1)["attention_mask"].sum())
        for text in ("car", PromptEncoder.VISUAL_TEXT)
    ]
    for (inputs, _), geometry_count, text_count in zip(
        detector.calls, (0, reference_token_count), text_token_counts, strict=True
    ):
        assert inputs["prompt_mask"].sum(dim=1).tolist() == [text_count + geometry_count + 1] * len(images)
        assert inputs["prompt_mask"][:, -1].tolist() == [1] * len(images)
        torch.testing.assert_close(inputs["prompt_features"][:, -1:], features["cls_token"])


def test_a_vision_part_without_the_cls_token_is_refused(recorded: tuple[Sam3Segmenter, RecordingRuntime]) -> None:
    segmenter, _ = recorded
    with pytest.raises(ValueError, match="must return cls_token; export the checkpoint again"):
        dataclasses.replace(segmenter.parts, vision=segmenter.parts.text)


def test_text_queries_match_the_model_forward(
    recorded: tuple[Sam3Segmenter, RecordingRuntime], model: Sam3Model, processor: Sam3Processor
) -> None:
    segmenter, detector = recorded
    images: list[Image.Image] = [noise_image(size, seed) for seed, size in enumerate(IMAGE_SIZES)]
    results = segmenter.segment_images(images, Prompt.from_class_names(("car", "dog")))
    assert [result.image_size for result in results] == [ImageSize.from_image(image) for image in images]
    assert len(detector.calls) == 2
    pixel_values: torch.Tensor = processor.image_processor(images=images, return_tensors="pt")["pixel_values"]
    for (_, outputs), text in zip(detector.calls, ("car", "dog"), strict=True):
        tokens: BatchEncoding = text_inputs(processor, text, len(images))
        with torch.inference_mode():
            expected: object = model(
                pixel_values=pixel_values,
                input_ids=tokens["input_ids"],
                attention_mask=tokens["attention_mask"],
                **no_box_inputs(len(images)),
            )
        assert_same_outputs(outputs, expected, PADDED_TOLERANCE)


def test_exemplars_of_several_images_match_the_padded_model_forward(
    recorded: tuple[Sam3Segmenter, RecordingRuntime], model: Sam3Model, processor: Sam3Processor
) -> None:
    segmenter, detector = recorded
    images: list[Image.Image] = [noise_image(size, seed) for seed, size in enumerate(IMAGE_SIZES)]
    first: BoxExemplars = BoxExemplars(
        positive_boxes=xyxy([[2.0, 3.0, 20.0, 18.0], [22.0, 5.0, 38.0, 25.0]]), negative_boxes=xyxy([[5, 20, 15, 28]])
    )
    second: BoxExemplars = BoxExemplars(positive_boxes=xyxy([[4.0, 10.0, 26.0, 40.0]]))
    exemplars: list[ImageExemplars | None] = [ImageExemplars({"car": first}), ImageExemplars({"car": second}), None]
    segmenter.segment_images(images, Prompt.from_class_names(("car",)), exemplars)
    assert len(detector.calls) == 2
    pixel_values: torch.Tensor = processor.image_processor(images=images, return_tensors="pt")["pixel_values"]
    (plain_inputs, plain_outputs), (exemplar_inputs, exemplar_outputs) = detector.calls
    assert len(plain_inputs["prompt_features"]) == 1
    plain_tokens: BatchEncoding = text_inputs(processor, "car", 1)
    exemplar_tokens: BatchEncoding = text_inputs(processor, "car", 2)
    boxes, labels = padded_box_inputs((first, second), images[:2])
    with torch.inference_mode():
        expected_plain: object = model(
            pixel_values=pixel_values[2:],
            input_ids=plain_tokens["input_ids"],
            attention_mask=plain_tokens["attention_mask"],
            **no_box_inputs(1),
        )
        expected_exemplars: object = model(
            pixel_values=pixel_values[:2],
            input_ids=exemplar_tokens["input_ids"],
            attention_mask=exemplar_tokens["attention_mask"],
            input_boxes=boxes,
            input_boxes_labels=labels,
        )
    assert_same_outputs(plain_outputs, expected_plain, PADDED_TOLERANCE)
    assert exemplar_inputs["prompt_mask"].sum(dim=1).tolist() == [
        int(exemplar_tokens["attention_mask"][0].sum()) + 3 + 1,
        int(exemplar_tokens["attention_mask"][0].sum()) + 1 + 1,
    ]
    assert_same_outputs(exemplar_outputs, expected_exemplars, PADDED_TOLERANCE)


def test_visual_queries_read_the_geometry_of_their_reference_images(
    sam3_concept_checkpoint: Path, model: Sam3Model, processor: Sam3Processor
) -> None:
    reference_image: Image.Image = noise_image((48, 40), seed=7)
    reference: VisualReference = VisualReference(image=reference_image, boxes=xyxy([[4.0, 6.0, 30.0, 34.0]]))
    parts: Sam3ConceptParts[ModelRuntime] = Sam3Segmenter.load_modules(
        checkpoint_of(sam3_concept_checkpoint)
    ).to_runtime(TorchDevicePlacement(Device.CPU, Precision.FLOAT32))
    encoding: PromptEncoding = PromptEncoder(parts, processor).encode(
        Prompt({"car": (TextQuery("car"), VisualQuery((reference,)))})
    )
    boxes, labels = padded_box_inputs([BoxExemplars(positive_boxes=reference.boxes)], [reference_image])
    with torch.inference_mode():
        vision = model.get_vision_features(
            pixel_values=processor.image_processor(images=[reference_image], return_tensors="pt")["pixel_values"]
        )
        geometry = model.geometry_encoder(
            box_embeddings=boxes,
            box_mask=torch.ones_like(labels, dtype=torch.bool),
            box_labels=labels,
            img_feats=vision.fpn_hidden_states[:-1],
            img_pos_embeds=vision.fpn_position_encoding[:-1],
        )
    start: int = PromptEncoder.TEXT_TOKEN_COUNT
    torch.testing.assert_close(
        encoding.features[1, start : start + 2], geometry.last_hidden_state[0], atol=TOLERANCE, rtol=TOLERANCE
    )
    assert encoding.attention_mask[1, start:].tolist() == [1, 1]
    assert encoding.attention_mask[0, start:].tolist() == [0, 0]


def test_instances_are_those_of_the_transformers_post_processing(
    model: Sam3Model, processor: Sam3Processor, sam3_concept_checkpoint: Path
) -> None:
    image: Image.Image = noise_image((90, 70), seed=1)
    with torch.no_grad():
        outputs = model(
            pixel_values=processor.image_processor(images=[image], return_tensors="pt")["pixel_values"],
            **text_inputs(processor, "a", 1),
            **no_box_inputs(1),
        )
    scores: torch.Tensor = outputs.pred_logits.sigmoid() * outputs.presence_logits.sigmoid()
    # In the widest gap between two scores, so that rounding moves none of them across the threshold.
    ordered: torch.Tensor = scores.flatten().sort().values
    gap: int = int(ordered.diff().argmax())
    threshold: float = float(ordered[gap : gap + 2].mean())
    expected = processor.post_process_instance_segmentation(outputs, threshold=threshold, target_sizes=[(70, 90)])[0]
    segmenter: Sam3Segmenter = Sam3Segmenter.from_checkpoint(
        SegmenterSettings(
            backend=SegmenterBackend.SAM3,
            weights=WeightsSettings(name=str(sam3_concept_checkpoint)),
            thresholds=DetectionThresholds(confidence_threshold=threshold, nms_iou_threshold=None),
            execution=RuntimeSettings(device=Device.CPU),
        ),
        checkpoint_of(sam3_concept_checkpoint),
    )
    result: SegmentationResult = segmenter.segment(image, Prompt.from_class_names(("a",)))
    expected_masks = expected["masks"].bool().numpy()
    is_filled = expected_masks.any(axis=(1, 2))
    order = np.argsort(-expected["scores"].numpy()[is_filled], kind="stable")
    assert 0 < len(result) < scores.numel()
    np.testing.assert_allclose(result.confidences, expected["scores"].numpy()[is_filled][order], atol=TOLERANCE)
    assert np.array_equal(result.masks, expected_masks[is_filled][order])


def test_a_text_too_long_for_the_model_is_named(recorded: tuple[Sam3Segmenter, RecordingRuntime]) -> None:
    segmenter, _ = recorded
    long_text: str = "a " * PromptEncoder.TEXT_TOKEN_COUNT
    with pytest.raises(ValueError, match="at most 32 tokens per text. got 34 for 'a a"):
        segmenter.segment(noise_image((40, 30), seed=0), Prompt.from_class_names(("b", long_text)))


class ReadyEncoder:
    """Returns ready encodings, so threads spend their time storing and reading them."""

    def __init__(self, prompts: Sequence[Prompt]) -> None:
        self.encodings: list[PromptEncoding] = [
            PromptEncoding(prompt, torch.zeros(1, 1, 1), torch.ones(1, 1)) for prompt in prompts
        ]

    def encode(self, prompt: Prompt) -> PromptEncoding:
        return next(encoding for encoding in self.encodings if encoding.prompt == prompt)


class EncodingSegmenter(Sam3Segmenter):
    def is_every_encoding_own(self, prompt: Prompt) -> bool:
        return all(self._encoding_of(prompt).prompt == prompt for _ in range(50_000))


def test_threads_segmenting_different_prompts_keep_their_own_encoding(
    recorded: tuple[Sam3Segmenter, RecordingRuntime], monkeypatch: pytest.MonkeyPatch
) -> None:
    base, _ = recorded
    segmenter: EncodingSegmenter = EncodingSegmenter(
        settings=base.settings, license=base.license, processor=base.processor, parts=base.parts
    )
    prompts: list[Prompt] = [Prompt.from_class_names((name,)) for name in "ab"]
    monkeypatch.setattr(segmenter, "_prompt_encoder", ReadyEncoder(prompts))
    interval: float = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(segmenter.is_every_encoding_own, prompts)) == [True, True]
    finally:
        sys.setswitchinterval(interval)


def test_boxes_replacing_the_text_run_once_for_all_queries_of_their_class(
    recorded: tuple[Sam3Segmenter, RecordingRuntime],
) -> None:
    segmenter, detector = recorded
    exemplars: ImageExemplars = ImageExemplars(
        {"car": BoxExemplars(positive_boxes=xyxy([[4.0, 6.0, 20.0, 24.0]]), is_text_ignored=True)}
    )
    prompt: Prompt = Prompt.from_texts({"car": ("car", "suv"), "dog": ("dog",)})
    result: SegmentationResult = segmenter.segment(noise_image((40, 30), seed=0), prompt, exemplars)
    assert len(detector.calls) == 2
    assert set(result.query_ids.tolist()) <= {0, 2}
