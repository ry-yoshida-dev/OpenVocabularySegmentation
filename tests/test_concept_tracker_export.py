import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import FloatArray
from geometry import Box2DFormat, Boxes2D
from inference_engine import (
    Device,
    OnnxExportSettings,
    Precision,
    RuntimeKind,
    RuntimeSettings,
    TritonModelConfig,
    TritonProtocol,
)
from inference_engine.testing import InProcessTritonServer
from PIL import Image
from tracking_scenarios import FRAME_COUNT, assert_same_concept_frames, concept_settings_of, noise_frames
from triton_serving import URL, serve

from open_vocabulary_segmentation import (
    ConceptFrame,
    ConceptTrackerLoader,
    ConceptTrackerSettings,
    Prompt,
    TextQuery,
    VisualQuery,
    VisualReference,
)
from open_vocabulary_segmentation.backends.model_weights_serializer import ModelWeightsSerializer
from open_vocabulary_segmentation.backends.sam.models.sam3.concept_tracker_export import (
    ExportedConceptTrackerModels,
)
from open_vocabulary_segmentation.backends.sam.models.sam3.concept_tracker_export.onnx import (
    ConceptTrackerOnnxExporter,
)

# ONNX Runtime and PyTorch sum in another order: masks agree exactly here, scores to float32 rounding that the memory
# of a track carries over its frames.
TOLERANCE: float = 1e-4
TRITON_PREFIX: str = "concept_tracker"
PARTS: tuple[str, ...] = (
    "vision",
    "text",
    "geometry",
    "detector",
    "single_mask_decoder",
    "multi_mask_decoder",
    "memory_attention",
    "memory_encoder",
)


def mixed_prompt(reference_image: Image.Image) -> Prompt:
    """A text query and a visual query, so every concept part runs."""
    boxes: Boxes2D[FloatArray] = Boxes2D.register(
        value=np.array([[8.0, 6.0, 40.0, 30.0]], dtype=np.float64), box2d_format=Box2DFormat.XYXY
    )
    reference: VisualReference = VisualReference(image=reference_image, boxes=boxes)
    return Prompt({"car": (TextQuery("car"),), "thing": (VisualQuery((reference,)),)})


def exported_settings(
    directory: Path, runtime: RuntimeKind, protocol: TritonProtocol = TritonProtocol.HTTP
) -> ConceptTrackerSettings:
    return dataclasses.replace(
        concept_settings_of(directory),
        execution=RuntimeSettings(device=Device.CPU, runtime=runtime, triton_url=URL, triton_protocol=protocol),
    )


def track_offline(settings: ConceptTrackerSettings, frames: list[Image.Image]) -> list[ConceptFrame]:
    return list(ConceptTrackerLoader.load(settings).start_session(frames, mixed_prompt(frames[0])).propagate())


@pytest.fixture(scope="module")
def onnx_export(sam3_video_checkpoint: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory: Path = tmp_path_factory.mktemp("sam3_video_onnx")
    ConceptTrackerOnnxExporter().export(concept_settings_of(sam3_video_checkpoint), directory)
    return directory


@pytest.fixture(scope="module")
def triton_export(sam3_video_checkpoint: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory: Path = tmp_path_factory.mktemp("sam3_video_triton")
    ConceptTrackerOnnxExporter().export(
        concept_settings_of(sam3_video_checkpoint),
        directory,
        OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix=TRITON_PREFIX),
    )
    return directory


def test_onnx_export_writes_the_parts_and_the_rest_of_the_model(sam3_video_checkpoint: Path, onnx_export: Path) -> None:
    assert ExportedConceptTrackerModels.read(onnx_export) == ExportedConceptTrackerModels(
        source_weights_path=str(sam3_video_checkpoint),
        runtime=RuntimeKind.ONNX,
        **{part: f"{part}.onnx" for part in PARTS},
    )
    assert (onnx_export / "processor_config.json").is_file()
    assert (onnx_export / "config.json").is_file()
    weights: dict[str, torch.Tensor] = torch.load(onnx_export / ModelWeightsSerializer.WEIGHTS_FILE, weights_only=True)
    assert {name.split(".")[0] for name in weights} == {"tracker_model"}
    replaced: tuple[str, ...] = tuple(
        f"tracker_model.{module}." for module in ("vision_encoder", "memory_attention", "memory_encoder")
    )
    assert not [name for name in weights if name.startswith(replaced)]
    assert {name for name in weights if name.startswith("tracker_model.mask_decoder.")} == {
        f"tracker_model.mask_decoder.{layer}.{parameter}"
        for layer in ("conv_s0", "conv_s1")
        for parameter in ("weight", "bias")
    }


def test_onnx_concept_tracking_matches_pytorch(sam3_video_checkpoint: Path, onnx_export: Path) -> None:
    onnx: ConceptTrackerSettings = exported_settings(onnx_export, RuntimeKind.ONNX)
    pytorch: ConceptTrackerSettings = concept_settings_of(sam3_video_checkpoint)
    frames: list[Image.Image] = noise_frames(FRAME_COUNT)
    tracked: list[ConceptFrame] = track_offline(onnx, frames)
    assert_same_concept_frames(tracked, track_offline(pytorch, frames), TOLERANCE, exact_track_ids=False)
    assert any(len(frame) > 0 for frame in tracked)
    prompt: Prompt = mixed_prompt(frames[0])
    stream = ConceptTrackerLoader.load(onnx).start_stream(prompt)
    reference = ConceptTrackerLoader.load(pytorch).start_stream(prompt)
    assert_same_concept_frames(
        [stream.track_next(frame) for frame in frames],
        [reference.track_next(frame) for frame in frames],
        TOLERANCE,
        exact_track_ids=False,
    )


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_triton_concept_tracking_matches_pytorch(
    monkeypatch: pytest.MonkeyPatch, sam3_video_checkpoint: Path, triton_export: Path, protocol: TritonProtocol
) -> None:
    server: InProcessTritonServer = serve(monkeypatch, triton_export, protocol)
    settings: ConceptTrackerSettings = exported_settings(triton_export, RuntimeKind.TRITON, protocol)
    frames: list[Image.Image] = noise_frames(FRAME_COUNT)
    tracked: list[ConceptFrame] = track_offline(settings, frames)
    assert_same_concept_frames(
        tracked, track_offline(concept_settings_of(sam3_video_checkpoint), frames), TOLERANCE, exact_track_ids=False
    )
    # SAM 3 video decodes tracks with the three-mask head only.
    assert {f"{TRITON_PREFIX}_{part}" for part in PARTS if part != "single_mask_decoder"} == set(server.requests)


def test_triton_export_serves_every_part_without_server_batching(sam3_video_checkpoint: Path, tmp_path: Path) -> None:
    ConceptTrackerOnnxExporter().export(
        concept_settings_of(sam3_video_checkpoint),
        tmp_path,
        OnnxExportSettings(
            runtime=RuntimeKind.TRITON,
            triton_model=TritonModelConfig(max_batch_size=4, tensorrt_precision=Precision.FLOAT16),
        ),
    )
    exported_models: ExportedConceptTrackerModels = ExportedConceptTrackerModels.read(tmp_path)
    assert exported_models.runtime is RuntimeKind.TRITON
    assert exported_models.vision == f"{sam3_video_checkpoint.name}_vision"
    for part in PARTS:
        model_name: str = getattr(exported_models, part)
        config: str = (tmp_path / "model_repository" / model_name / "config.pbtxt").read_text(encoding="utf-8")
        assert "max_batch_size: 0" in config
        assert 'value: "FP16"' in config


def test_concept_exports_load_with_their_own_runtime_only(onnx_export: Path, triton_export: Path) -> None:
    with pytest.raises(ValueError, match="exported for runtime onnx, not triton"):
        ConceptTrackerLoader.load(exported_settings(onnx_export, RuntimeKind.TRITON))
    with pytest.raises(ValueError, match="exported for runtime triton, not onnx"):
        ConceptTrackerLoader.load(exported_settings(triton_export, RuntimeKind.ONNX))


def test_only_pytorch_concept_checkpoints_are_exported(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="runtime pytorch"):
        ConceptTrackerOnnxExporter().export(exported_settings(tmp_path, RuntimeKind.ONNX), tmp_path / "onnx")
    assert not (tmp_path / "onnx").exists()
