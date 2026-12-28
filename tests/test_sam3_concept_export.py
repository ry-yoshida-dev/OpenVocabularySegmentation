import dataclasses
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import FloatArray
from geometry import Box2DFormat, Boxes2D
from inference_engine import ModelRuntime, RuntimeSettings, TorchDevicePlacement
from inference_engine.testing import InProcessTritonServer
from local_checkpoint import checkpoint_of
from model_downloader import WeightsSettings
from PIL import Image
from recording_runtime import RecordingRuntime
from transformers import Sam3Processor
from triton_serving import URL, serve

from open_vocabulary_segmentation import (
    BoxExemplars,
    DetectionThresholds,
    DetectorBackend,
    DetectorSettings,
    Device,
    ImageExemplars,
    OnnxExportSettings,
    OpenVocabularySegmenter,
    Precision,
    Prompt,
    RuntimeKind,
    SegmenterBackend,
    SegmenterSettings,
    SemanticSegmentationResult,
    TextQuery,
    TritonModelConfig,
    TritonProtocol,
    VisualQuery,
    VisualReference,
    load_segmenter,
)
from open_vocabulary_segmentation.backends.sam.models.sam3 import Sam3Segmenter
from open_vocabulary_segmentation.backends.sam.models.sam3.concept_export import ExportedConceptModels
from open_vocabulary_segmentation.backends.sam.models.sam3.concept_export.onnx import (
    Sam3ConceptOnnxExporter,
)
from open_vocabulary_segmentation.backends.sam.models.sam3.parts import Sam3ConceptParts, Sam3DetectorModule
from open_vocabulary_segmentation.loading.checkpoint import Checkpoint

# Absolute tolerance on logits: the export runs eager attention and ONNX Runtime kernels, PyTorch SDPA.
TOLERANCE: float = 1e-4
RANDOM: np.random.Generator = np.random.default_rng(3)
IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (30, 40, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (50, 30, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (36, 36, 3), dtype=np.uint8)),
]


def xyxy(values: list[list[float]]) -> Boxes2D[FloatArray]:
    return Boxes2D.register(value=np.array(values, dtype=np.float64), box2d_format=Box2DFormat.XYXY)


REFERENCE: VisualReference = VisualReference(
    image=Image.fromarray(RANDOM.integers(0, 256, (40, 48, 3), dtype=np.uint8)), boxes=xyxy([[4.0, 6.0, 30.0, 34.0]])
)
PROMPT: Prompt = Prompt({"car": (TextQuery("car"), VisualQuery((REFERENCE,))), "dog": (TextQuery("dog"),)})
EXEMPLARS: list[ImageExemplars | None] = [
    ImageExemplars(
        {
            "car": BoxExemplars(
                positive_boxes=xyxy([[2.0, 3.0, 20.0, 18.0], [22.0, 5.0, 38.0, 25.0]]),
                negative_boxes=xyxy([[5.0, 20.0, 15.0, 28.0]]),
            )
        }
    ),
    ImageExemplars({"car": BoxExemplars(positive_boxes=xyxy([[4.0, 10.0, 26.0, 40.0]]))}),
    None,
]


def torch_settings(checkpoint: Path) -> SegmenterSettings:
    return SegmenterSettings(
        backend=SegmenterBackend.SAM3,
        weights=WeightsSettings(name=str(checkpoint)),
        thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
        execution=RuntimeSettings(device=Device.CPU, batch_size=3),
    )


def exported_settings(
    checkpoint: Path, directory: Path, runtime: RuntimeKind, protocol: TritonProtocol = TritonProtocol.HTTP
) -> SegmenterSettings:
    settings: SegmenterSettings = torch_settings(checkpoint)
    execution: RuntimeSettings = dataclasses.replace(
        settings.execution, runtime=runtime, triton_url=URL, triton_protocol=protocol
    )
    return dataclasses.replace(settings, weights=WeightsSettings(name=str(directory)), execution=execution)


def recorded_segmenter(
    settings: SegmenterSettings, parts: Sam3ConceptParts[ModelRuntime]
) -> tuple[Sam3Segmenter, RecordingRuntime]:
    detector: RecordingRuntime = RecordingRuntime(parts.detector)
    checkpoint: Checkpoint = checkpoint_of(Path(settings.weights.name))
    return Sam3Segmenter(
        settings=settings,
        license=checkpoint.license,
        processor=checkpoint.load_processor(Sam3Processor),
        parts=dataclasses.replace(parts, detector=detector),
    ), detector


def exported_parts(settings: SegmenterSettings) -> Sam3ConceptParts[ModelRuntime]:
    directory: Path = Path(settings.weights.name)
    exported_models: ExportedConceptModels = ExportedConceptModels.read(directory)
    parts: list[ModelRuntime] = [
        settings.execution.open_model(directory, name)
        for name in (exported_models.vision, exported_models.text, exported_models.geometry, exported_models.detector)
    ]
    return Sam3ConceptParts(vision=parts[0], text=parts[1], geometry=parts[2], detector=parts[3])


def run_everything(segmenter: Sam3Segmenter) -> list[SemanticSegmentationResult]:
    segmenter.segment_images(IMAGES, PROMPT, EXEMPLARS)
    return segmenter.segment_semantic_images(IMAGES, PROMPT, EXEMPLARS)


def assert_same_detections(
    calls: Sequence[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]],
    expected_calls: Sequence[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]],
) -> None:
    assert len(calls) == len(expected_calls)
    for (inputs, outputs), (expected_inputs, expected_outputs) in zip(calls, expected_calls, strict=True):
        assert torch.equal(inputs["prompt_mask"].cpu(), expected_inputs["prompt_mask"].cpu())
        for name in Sam3DetectorModule.OUTPUT_NAMES:
            torch.testing.assert_close(outputs[name].cpu(), expected_outputs[name].cpu(), atol=TOLERANCE, rtol=0.0)


@pytest.fixture(scope="module")
def expected(sam3_concept_checkpoint: Path) -> tuple[list[SemanticSegmentationResult], RecordingRuntime]:
    settings: SegmenterSettings = torch_settings(sam3_concept_checkpoint)
    parts: Sam3ConceptParts[ModelRuntime] = Sam3Segmenter.load_modules(
        checkpoint_of(sam3_concept_checkpoint)
    ).to_runtime(TorchDevicePlacement(Device.CPU, Precision.FLOAT32))
    segmenter, detector = recorded_segmenter(settings, parts)
    return run_everything(segmenter), detector


@pytest.fixture(scope="module")
def onnx_export(sam3_concept_checkpoint: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory: Path = tmp_path_factory.mktemp("sam3_concept_onnx")
    Sam3ConceptOnnxExporter().export(torch_settings(sam3_concept_checkpoint), directory)
    return directory


@pytest.fixture(scope="module")
def triton_export(sam3_concept_checkpoint: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory: Path = tmp_path_factory.mktemp("sam3_concept_triton")
    Sam3ConceptOnnxExporter().export(
        torch_settings(sam3_concept_checkpoint),
        directory,
        OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="concept"),
    )
    return directory


def test_onnx_export_writes_the_parts_processor_and_exported_models(
    sam3_concept_checkpoint: Path, onnx_export: Path
) -> None:
    exported_models: ExportedConceptModels = ExportedConceptModels.read(onnx_export)
    assert exported_models == ExportedConceptModels(
        source_weights_path=str(sam3_concept_checkpoint),
        runtime=RuntimeKind.ONNX,
        vision="vision.onnx",
        text="text.onnx",
        geometry="geometry.onnx",
        detector="detector.onnx",
    )
    assert (onnx_export / "processor_config.json").is_file()
    segmenter: OpenVocabularySegmenter = load_segmenter(
        exported_settings(sam3_concept_checkpoint, onnx_export, RuntimeKind.ONNX)
    )
    assert isinstance(segmenter, Sam3Segmenter)


def test_onnx_segmenter_matches_the_pytorch_segmenter(
    sam3_concept_checkpoint: Path,
    onnx_export: Path,
    expected: tuple[list[SemanticSegmentationResult], RecordingRuntime],
) -> None:
    settings: SegmenterSettings = exported_settings(sam3_concept_checkpoint, onnx_export, RuntimeKind.ONNX)
    segmenter, detector = recorded_segmenter(settings, exported_parts(settings))
    semantics: list[SemanticSegmentationResult] = run_everything(segmenter)
    expected_semantics, expected_detector = expected
    assert_same_detections(detector.calls, expected_detector.calls)
    for semantic, expected_semantic in zip(semantics, expected_semantics, strict=True):
        np.testing.assert_allclose(semantic.class_probabilities, expected_semantic.class_probabilities, atol=TOLERANCE)


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_triton_segmenter_matches_the_pytorch_segmenter(
    monkeypatch: pytest.MonkeyPatch,
    sam3_concept_checkpoint: Path,
    triton_export: Path,
    expected: tuple[list[SemanticSegmentationResult], RecordingRuntime],
    protocol: TritonProtocol,
) -> None:
    server: InProcessTritonServer = serve(monkeypatch, triton_export, protocol)
    settings: SegmenterSettings = exported_settings(
        sam3_concept_checkpoint, triton_export, RuntimeKind.TRITON, protocol
    )
    assert isinstance(load_segmenter(settings), Sam3Segmenter)
    segmenter, detector = recorded_segmenter(settings, exported_parts(settings))
    run_everything(segmenter)
    assert_same_detections(detector.calls, expected[1].calls)
    assert {"concept_vision", "concept_text", "concept_geometry", "concept_detector"} == set(server.requests)


def test_triton_export_serves_geometry_and_detector_without_server_batching(
    sam3_concept_checkpoint: Path, tmp_path: Path
) -> None:
    Sam3ConceptOnnxExporter().export(
        torch_settings(sam3_concept_checkpoint),
        tmp_path,
        OnnxExportSettings(
            runtime=RuntimeKind.TRITON,
            triton_model=TritonModelConfig(max_batch_size=4, tensorrt_precision=Precision.FLOAT16),
        ),
    )
    exported_models: ExportedConceptModels = ExportedConceptModels.read(tmp_path)
    prefix: str = sam3_concept_checkpoint.name
    assert exported_models.runtime is RuntimeKind.TRITON
    assert exported_models.vision == f"{prefix}_vision"
    repository: Path = tmp_path / "model_repository"

    def config_of(name: str) -> str:
        return (repository / name / "config.pbtxt").read_text(encoding="utf-8")

    for batched in (exported_models.vision, exported_models.text):
        assert "max_batch_size: 4" in config_of(batched)
    for unbatched in (exported_models.geometry, exported_models.detector):
        assert "max_batch_size: 0" in config_of(unbatched)
        assert 'value: "FP16"' in config_of(unbatched)


def test_exports_load_with_their_own_runtime_only(
    monkeypatch: pytest.MonkeyPatch, sam3_concept_checkpoint: Path, onnx_export: Path, triton_export: Path
) -> None:
    with pytest.raises(ValueError, match="exported for runtime onnx, not triton"):
        load_segmenter(exported_settings(sam3_concept_checkpoint, onnx_export, RuntimeKind.TRITON))
    with pytest.raises(ValueError, match="exported for runtime triton, not onnx"):
        load_segmenter(exported_settings(sam3_concept_checkpoint, triton_export, RuntimeKind.ONNX))


def test_only_pytorch_sam3_checkpoints_are_exported(sam3_concept_checkpoint: Path, tmp_path: Path) -> None:
    settings: SegmenterSettings = torch_settings(sam3_concept_checkpoint)
    with pytest.raises(ValueError, match="runtime pytorch"):
        Sam3ConceptOnnxExporter().export(
            exported_settings(sam3_concept_checkpoint, tmp_path, RuntimeKind.ONNX), tmp_path / "onnx"
        )
    with pytest.raises(ValueError, match="only sam3 concept segmentation"):
        Sam3ConceptOnnxExporter().export(
            dataclasses.replace(settings, backend=SegmenterBackend.FLORENCE2), tmp_path / "florence2"
        )
    box_prompted: SegmenterSettings = dataclasses.replace(
        settings,
        backend=SegmenterBackend.SAM2,
        box_detector=DetectorSettings(
            backend=DetectorBackend.OWL_VIT,
            weights=WeightsSettings(name="unused"),
            thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
        ),
    )
    with pytest.raises(ValueError, match="promptable_settings"):
        Sam3ConceptOnnxExporter().export(box_prompted, tmp_path / "sam2")
    assert not (tmp_path / "florence2").exists()
    assert not (tmp_path / "sam2").exists()
    assert not (tmp_path / "onnx").exists()
