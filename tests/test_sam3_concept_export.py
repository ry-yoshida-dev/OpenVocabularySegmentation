import dataclasses
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import FloatArray
from geometry import Box2DFormat, Boxes2D
from inference_engine import ModelRuntime, TorchRuntime
from inference_engine.testing import InProcessTritonServer
from PIL import Image
from recording_graph import RecordingGraph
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
    RuntimeSettings,
    SegmentationThresholds,
    SegmenterBackend,
    SegmenterSettings,
    SemanticSegmentationResult,
    TextQuery,
    TritonModelConfig,
    TritonProtocol,
    VisualQuery,
    VisualReference,
)
from open_vocabulary_segmentation.backends.sam3 import Sam3Segmenter
from open_vocabulary_segmentation.backends.sam3.concept_export import ConceptExportManifest, Sam3ConceptOnnxExporter
from open_vocabulary_segmentation.backends.sam3.concept_export.source import ConceptExportSource
from open_vocabulary_segmentation.backends.sam3.graphs import Sam3ConceptTowers, Sam3DetectorGraph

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
        weights_path=str(checkpoint),
        thresholds=SegmentationThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
        execution=RuntimeSettings(batch_size=3, device=Device.CPU),
    )


def exported_settings(checkpoint: Path, directory: Path, runtime: RuntimeKind) -> SegmenterSettings:
    settings: SegmenterSettings = torch_settings(checkpoint)
    return dataclasses.replace(
        settings,
        weights_path=str(directory),
        execution=dataclasses.replace(settings.execution, runtime=runtime, triton_url=URL),
    )


def recorded_segmenter(settings: SegmenterSettings, towers: Sam3ConceptTowers) -> tuple[Sam3Segmenter, RecordingGraph]:
    detector: RecordingGraph = RecordingGraph(towers.detector)
    return Sam3Segmenter(settings, dataclasses.replace(towers, detector=detector)), detector


def exported_towers(settings: SegmenterSettings) -> Sam3ConceptTowers:
    directory: Path = Path(settings.weights_path)
    manifest: ConceptExportManifest = ConceptExportManifest.read(directory)
    graphs: list[ModelRuntime] = [
        settings.execution.open_model(directory, name)
        for name in (manifest.vision, manifest.text, manifest.geometry, manifest.detector)
    ]
    return Sam3ConceptTowers(vision=graphs[0], text=graphs[1], geometry=graphs[2], detector=graphs[3])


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
        for name in Sam3DetectorGraph.OUTPUT_NAMES:
            torch.testing.assert_close(outputs[name].cpu(), expected_outputs[name].cpu(), atol=TOLERANCE, rtol=0.0)


@pytest.fixture(scope="module")
def expected(sam3_concept_checkpoint: Path) -> tuple[list[SemanticSegmentationResult], RecordingGraph]:
    settings: SegmenterSettings = torch_settings(sam3_concept_checkpoint)
    towers: Sam3ConceptTowers = Sam3Segmenter.load_modules(settings.checkpoint_loader()).to_towers(
        TorchRuntime(Device.CPU, Precision.FLOAT32)
    )
    segmenter, detector = recorded_segmenter(settings, towers)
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


def test_onnx_export_writes_the_graphs_processor_and_manifest(sam3_concept_checkpoint: Path, onnx_export: Path) -> None:
    manifest: ConceptExportManifest = ConceptExportManifest.read(onnx_export)
    assert manifest == ConceptExportManifest(
        source_weights_path=str(sam3_concept_checkpoint),
        runtime=RuntimeKind.ONNX,
        vision="vision.onnx",
        text="text.onnx",
        geometry="geometry.onnx",
        detector="detector.onnx",
    )
    assert (onnx_export / "processor_config.json").is_file()
    segmenter: OpenVocabularySegmenter = exported_settings(
        sam3_concept_checkpoint, onnx_export, RuntimeKind.ONNX
    ).build()
    assert isinstance(segmenter, Sam3Segmenter)


def test_onnx_segmenter_matches_the_pytorch_segmenter(
    sam3_concept_checkpoint: Path,
    onnx_export: Path,
    expected: tuple[list[SemanticSegmentationResult], RecordingGraph],
) -> None:
    settings: SegmenterSettings = exported_settings(sam3_concept_checkpoint, onnx_export, RuntimeKind.ONNX)
    segmenter, detector = recorded_segmenter(settings, exported_towers(settings))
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
    expected: tuple[list[SemanticSegmentationResult], RecordingGraph],
    protocol: TritonProtocol,
) -> None:
    server: InProcessTritonServer = serve(monkeypatch, triton_export, protocol)
    exported: SegmenterSettings = exported_settings(sam3_concept_checkpoint, triton_export, RuntimeKind.TRITON)
    settings: SegmenterSettings = dataclasses.replace(
        exported, execution=dataclasses.replace(exported.execution, triton_protocol=protocol)
    )
    assert isinstance(settings.build(), Sam3Segmenter)
    segmenter, detector = recorded_segmenter(settings, exported_towers(settings))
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
    manifest: ConceptExportManifest = ConceptExportManifest.read(tmp_path)
    prefix: str = sam3_concept_checkpoint.name
    assert manifest.runtime is RuntimeKind.TRITON
    assert manifest.vision == f"{prefix}_{ConceptExportSource.VISION_ROLE}"
    repository: Path = tmp_path / "model_repository"

    def config_of(name: str) -> str:
        return (repository / name / "config.pbtxt").read_text(encoding="utf-8")

    for batched in (manifest.vision, manifest.text):
        assert "max_batch_size: 4" in config_of(batched)
    for unbatched in (manifest.geometry, manifest.detector):
        assert "max_batch_size: 0" in config_of(unbatched)
        assert 'value: "FP16"' in config_of(unbatched)


def test_exports_load_with_their_own_runtime_only(
    monkeypatch: pytest.MonkeyPatch, sam3_concept_checkpoint: Path, onnx_export: Path, triton_export: Path
) -> None:
    with pytest.raises(ValueError, match="exported for runtime onnx, not triton"):
        exported_settings(sam3_concept_checkpoint, onnx_export, RuntimeKind.TRITON).build()
    with pytest.raises(ValueError, match="exported for runtime triton, not onnx"):
        exported_settings(sam3_concept_checkpoint, triton_export, RuntimeKind.ONNX).build()


def test_only_pytorch_sam3_checkpoints_are_exported(sam3_concept_checkpoint: Path, tmp_path: Path) -> None:
    settings: SegmenterSettings = torch_settings(sam3_concept_checkpoint)
    with pytest.raises(ValueError, match="runtime pytorch"):
        Sam3ConceptOnnxExporter().export(
            dataclasses.replace(settings, execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX)),
            tmp_path / "onnx",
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
            weights_path="unused",
            thresholds=DetectionThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
        ),
    )
    with pytest.raises(ValueError, match="promptable_settings"):
        Sam3ConceptOnnxExporter().export(box_prompted, tmp_path / "sam2")
    assert not (tmp_path / "florence2").exists()
    assert not (tmp_path / "sam2").exists()
    assert not (tmp_path / "onnx").exists()
    with pytest.raises(ValueError, match="florence2 is not exported"):
        dataclasses.replace(
            settings,
            backend=SegmenterBackend.FLORENCE2,
            execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX),
        )
    with pytest.raises(ValueError, match="needs precision float32"):
        dataclasses.replace(
            settings,
            execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX, precision=Precision.FLOAT16),
        )
