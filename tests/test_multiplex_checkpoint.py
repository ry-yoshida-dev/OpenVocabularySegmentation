"""SAM 3.1 checkpoints with Meta's file and tensor names, loaded into the models of ``transformers``."""

import dataclasses
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from inference_engine import Device, RuntimeSettings
from local_checkpoint import checkpoint_of
from model_downloader import UnsafeFormatError, UnsafePickleError, WeightsSettings
from multiplex_checkpoint_writer import UNUSED_TENSORS, WEIGHTS_FILE
from PIL import Image
from tracking_scenarios import concept_settings_of, settings_of
from transformers import Sam3VideoModel

from open_vocabulary_segmentation import (
    ConceptTrackerLoader,
    DetectionThresholds,
    ObjectPrompt,
    ObjectSegmentationResult,
    ObjectTrackerBackend,
    Prompt,
    PromptableBackend,
    PromptableSegmenterSettings,
    RuntimeKind,
    SegmentationResult,
    SegmenterBackend,
    SegmenterSettings,
    load_promptable_segmenter,
    load_segmenter,
)
from open_vocabulary_segmentation.backends.sam.mask_decoder.export.onnx import PromptableSegmenterOnnxExporter
from open_vocabulary_segmentation.backends.sam.memory_tracker.export.onnx import ObjectTrackerOnnxExporter
from open_vocabulary_segmentation.backends.sam.models.sam3.concept_export.onnx import Sam3ConceptOnnxExporter
from open_vocabulary_segmentation.backends.sam.models.sam3.multiplex_checkpoint import (
    MultiplexCheckpoint,
    TensorConverter,
    TensorLayout,
    TensorRule,
)
from open_vocabulary_segmentation.loading.checkpoint import Checkpoint

TOLERANCE: float = 1e-3
ONNX_ON_CPU: RuntimeSettings = RuntimeSettings(device=Device.CPU, runtime=RuntimeKind.ONNX)

type TensorEdit = Callable[[dict[str, torch.Tensor]], None]


class CodeRunner:
    """Object whose pickle calls a function when it is loaded."""

    def __reduce__(self) -> tuple[Callable[..., object], tuple[object, ...]]:
        return print, ("the pickle ran code.",)


def pickled(directory: Path, is_pickle_allowed: bool = True) -> Checkpoint:
    return dataclasses.replace(checkpoint_of(directory), is_pickle_allowed=is_pickle_allowed)


def edited(source: Path, directory: Path, edit: TensorEdit) -> Checkpoint:
    shutil.copytree(source, directory)
    tensors: dict[str, torch.Tensor] = torch.load(directory / WEIGHTS_FILE, weights_only=True)
    edit(tensors)
    torch.save(tensors, directory / WEIGHTS_FILE)
    return pickled(directory)


def weights_of(directory: Path) -> WeightsSettings:
    return WeightsSettings(name=str(directory), is_pickle_allowed=True)


def noise_image() -> Image.Image:
    return Image.fromarray(np.random.default_rng(0).integers(0, 256, (40, 60, 3), dtype=np.uint8))


def test_the_detector_has_every_weight_of_the_checkpoint(
    sam31_checkpoint: Path, sam31_reference: Sam3VideoModel
) -> None:
    loaded: dict[str, torch.Tensor] = MultiplexCheckpoint(pickled(sam31_checkpoint)).load_detector().state_dict()
    expected: dict[str, torch.Tensor] = sam31_reference.get_submodule("detector_model").state_dict()
    assert set(loaded) == set(expected)
    assert all(torch.equal(loaded[name], weight) for name, weight in expected.items())


def test_the_promptable_model_has_every_weight_of_the_interactive_heads(
    sam31_checkpoint: Path, sam31_reference: Sam3VideoModel
) -> None:
    model = MultiplexCheckpoint(pickled(sam31_checkpoint)).load_promptable_model()
    expected: dict[str, torch.Tensor] = {
        f"vision_encoder.backbone.{name}": weight
        for name, weight in sam31_reference.get_submodule("detector_model.vision_encoder.backbone").state_dict().items()
    }
    expected |= {
        f"vision_encoder.neck.{n}": weight
        for n, weight in sam31_reference.get_submodule("tracker_neck").state_dict().items()
    }
    tracker: dict[str, torch.Tensor] = sam31_reference.get_submodule("tracker_model").state_dict()
    loaded: dict[str, torch.Tensor] = model.state_dict()
    for name, weight in loaded.items():
        assert torch.equal(weight, expected[name] if name in expected else tracker[name]), name


def test_sam31_segments_concepts_as_its_export_does(sam31_checkpoint: Path, tmp_path: Path) -> None:
    settings: SegmenterSettings = SegmenterSettings(
        backend=SegmenterBackend.SAM3,
        weights=weights_of(sam31_checkpoint),
        thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
        execution=RuntimeSettings(device=Device.CPU),
    )
    prompt: Prompt = Prompt.from_class_names(("a", "b"))
    expected: SegmentationResult = load_segmenter(settings).segment(noise_image(), prompt)
    assert len(expected) == 2
    Sam3ConceptOnnxExporter().export(settings, tmp_path)
    exported: SegmenterSettings = dataclasses.replace(
        settings, weights=WeightsSettings(name=str(tmp_path)), execution=ONNX_ON_CPU
    )
    result: SegmentationResult = load_segmenter(exported).segment(noise_image(), prompt)
    np.testing.assert_allclose(result.confidences, expected.confidences, atol=TOLERANCE)
    assert (result.masks == expected.masks).mean() > 1.0 - TOLERANCE


def test_sam31_segments_prompted_objects_as_its_export_does(sam31_checkpoint: Path, tmp_path: Path) -> None:
    settings: PromptableSegmenterSettings = PromptableSegmenterSettings(
        backend=PromptableBackend.SAM3,
        weights=weights_of(sam31_checkpoint),
        execution=RuntimeSettings(device=Device.CPU),
    )
    prompts: list[ObjectPrompt] = [
        ObjectPrompt.from_coordinates(positive_points=[(20, 20)]),
        ObjectPrompt.from_coordinates(box_xyxy=(5, 5, 40, 30)),
    ]
    expected: ObjectSegmentationResult = load_promptable_segmenter(settings).segment(noise_image(), prompts)
    assert expected.masks.shape == (2, 40, 60)
    PromptableSegmenterOnnxExporter().export(settings, tmp_path)
    exported: PromptableSegmenterSettings = dataclasses.replace(
        settings, weights=WeightsSettings(name=str(tmp_path)), execution=ONNX_ON_CPU
    )
    result: ObjectSegmentationResult = load_promptable_segmenter(exported).segment(noise_image(), prompts)
    np.testing.assert_allclose(result.scores, expected.scores, atol=TOLERANCE)
    assert (result.masks == expected.masks).mean() > 1.0 - TOLERANCE


def test_a_tensor_the_converter_does_not_know_is_refused(sam31_checkpoint: Path, tmp_path: Path) -> None:
    checkpoint: Checkpoint = edited(
        sam31_checkpoint, tmp_path / "edited", lambda tensors: tensors.update({"detector.new_head": torch.ones(1)})
    )
    with pytest.raises(ValueError, match=r"detector\.new_head"):
        MultiplexCheckpoint(checkpoint).load_detector()


def test_a_missing_tensor_is_refused(sam31_checkpoint: Path, tmp_path: Path) -> None:
    def drop(tensors: dict[str, torch.Tensor]) -> None:
        del tensors["detector.transformer.decoder.query_embed.weight"]

    checkpoint: Checkpoint = edited(sam31_checkpoint, tmp_path / "edited", drop)
    with pytest.raises(ValueError, match="query_embed"):
        MultiplexCheckpoint(checkpoint).load_detector()


def test_the_pickle_is_only_read_when_the_settings_allow_it(sam31_checkpoint: Path) -> None:
    checkpoint: MultiplexCheckpoint = MultiplexCheckpoint(pickled(sam31_checkpoint, is_pickle_allowed=False))
    with pytest.raises(UnsafeFormatError) as error:
        checkpoint.load_detector()
    assert "is_pickle_allowed" in error.value.__notes__[0]


def test_a_pickle_that_runs_code_is_refused(
    sam31_checkpoint: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory: Path = tmp_path / "unsafe"
    shutil.copytree(sam31_checkpoint, directory)
    torch.save({"detector.new_head": CodeRunner()}, directory / WEIGHTS_FILE)
    with pytest.raises(UnsafePickleError, match=r"__builtin__\.print"):
        MultiplexCheckpoint(pickled(directory)).load_detector()
    assert capsys.readouterr().out == ""


def test_concept_tracking_and_tracker_exports_refuse_sam31(sam31_checkpoint: Path, tmp_path: Path) -> None:
    # The settings do not allow pickles, so an attempt to read the weights would fail with another error.
    with pytest.raises(ValueError, match="not supported for concept tracking"):
        ConceptTrackerLoader.load(concept_settings_of(sam31_checkpoint))
    with pytest.raises(ValueError, match="not supported for exporting its tracker"):
        ObjectTrackerOnnxExporter().export(settings_of(ObjectTrackerBackend.SAM3, sam31_checkpoint), tmp_path)


def test_a_sam3_checkpoint_is_not_taken_for_sam31(sam3_video_checkpoint: Path) -> None:
    checkpoint: Checkpoint = checkpoint_of(sam3_video_checkpoint)
    assert not MultiplexCheckpoint.is_present_in(checkpoint)
    MultiplexCheckpoint.refuse(checkpoint, "a test")
    with pytest.raises(FileNotFoundError):
        MultiplexCheckpoint(checkpoint)


def test_tensors_left_out_on_purpose_give_no_weight() -> None:
    assert TensorConverter().convert(UNUSED_TENSORS) == {}


def test_two_tensors_of_one_weight_are_refused() -> None:
    converter: TensorConverter = TensorConverter((TensorRule.renamed("source.{index}", "target"),), ())
    with pytest.raises(ValueError, match="target"):
        converter.convert({"source.0": torch.ones(1), "source.1": torch.ones(1)})


def test_a_placeholder_stands_for_text_without_a_dot() -> None:
    rule: TensorRule = TensorRule.renamed("layers.{layer}.norm{norm}.weight", "blocks.{layer}.layer_norm{norm}.weight")
    assert set(rule.convert("layers.12.norm3.weight", torch.ones(1))) == {"blocks.12.layer_norm3.weight"}
    assert not rule.is_for("layers.1.2.norm3.weight")
    assert not rule.is_for("layers.1.norm3.weights")
    with pytest.raises(ValueError, match="does not match"):
        rule.convert("layers.1.bias", torch.ones(1))


def test_stacked_projections_need_three_targets() -> None:
    with pytest.raises(ValueError, match="3 targets"):
        TensorRule("source", ("query", "key"), TensorLayout.PROJECTIONS)
