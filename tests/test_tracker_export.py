import dataclasses
from pathlib import Path

import pytest
import torch
from inference_engine import OnnxExportSettings, Precision, RuntimeKind, TritonModelConfig, TritonProtocol
from inference_engine.testing import InProcessTritonServer
from tracking_scenarios import (
    BOX_PROMPT,
    FRAME_COUNT,
    MASK_PROMPT,
    assert_same_frames,
    noise_frames,
    settings_of,
    track_offline,
    track_stream,
)
from triton_serving import URL, serve

from open_vocabulary_segmentation import ObjectPrompt, ObjectTrackerSettings, TrackedFrame, TrackerBackend
from open_vocabulary_segmentation.backends.memory_tracker import MemoryObjectTracker
from open_vocabulary_segmentation.backends.memory_tracker.export import TrackerExportManifest, TrackerOnnxExporter

# ONNX Runtime and PyTorch sum in another order: presence scores agree to float32 rounding, masks exactly here.
TOLERANCE: float = 1e-5
TRITON_PREFIX: str = "tracker"


def exported_settings(backend: TrackerBackend, directory: Path, runtime: RuntimeKind) -> ObjectTrackerSettings:
    settings: ObjectTrackerSettings = settings_of(backend, directory)
    return dataclasses.replace(
        settings,
        execution=dataclasses.replace(
            settings.execution, runtime=runtime, triton_url=URL if runtime is RuntimeKind.TRITON else "localhost:8000"
        ),
    )


def added_prompt_of(backend: TrackerBackend) -> ObjectPrompt:
    # The transformers EdgeTAM video model fails on frames mixing mask-prompted and other objects (test_tracker_graphs).
    return BOX_PROMPT if backend is TrackerBackend.EDGETAM else MASK_PROMPT


@pytest.fixture(scope="module")
def onnx_exports(
    tracker_checkpoints: dict[TrackerBackend, Path], tmp_path_factory: pytest.TempPathFactory
) -> dict[TrackerBackend, Path]:
    directories: dict[TrackerBackend, Path] = {}
    for backend, checkpoint in tracker_checkpoints.items():
        directories[backend] = tmp_path_factory.mktemp(f"{backend.value}_tracker_onnx")
        TrackerOnnxExporter().export(settings_of(backend, checkpoint), directories[backend])
    return directories


@pytest.fixture(scope="module")
def triton_export(tracker_checkpoints: dict[TrackerBackend, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory: Path = tmp_path_factory.mktemp("sam2_tracker_triton")
    TrackerOnnxExporter().export(
        settings_of(TrackerBackend.SAM2, tracker_checkpoints[TrackerBackend.SAM2]),
        directory,
        OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix=TRITON_PREFIX),
    )
    return directory


def test_onnx_export_writes_the_graphs_and_the_rest_of_the_model(
    tracker_checkpoints: dict[TrackerBackend, Path], onnx_exports: dict[TrackerBackend, Path]
) -> None:
    for backend, directory in onnx_exports.items():
        assert TrackerExportManifest.read(directory) == TrackerExportManifest(
            source_weights_path=str(tracker_checkpoints[backend]),
            runtime=RuntimeKind.ONNX,
            vision="vision.onnx",
            single_mask_decoder="single_mask_decoder.onnx",
            multi_mask_decoder="multi_mask_decoder.onnx",
            memory_attention="memory_attention.onnx",
            memory_encoder="memory_encoder.onnx",
        )
        assert (directory / "processor_config.json").is_file()
        assert (directory / "config.json").is_file()
        weights: dict[str, torch.Tensor] = torch.load(
            directory / MemoryObjectTracker.EXPORTED_WEIGHTS_FILE, weights_only=True
        )
        replaced: tuple[str, ...] = ("vision_encoder.", "memory_attention.", "memory_encoder.")
        assert not [name for name in weights if name.startswith(replaced)]
        assert {name for name in weights if name.startswith("mask_decoder.")} == {
            "mask_decoder.conv_s0.weight",
            "mask_decoder.conv_s0.bias",
            "mask_decoder.conv_s1.weight",
            "mask_decoder.conv_s1.bias",
        }


@pytest.mark.parametrize("backend", list(TrackerBackend))
def test_onnx_tracking_matches_pytorch(
    backend: TrackerBackend,
    tracker_checkpoints: dict[TrackerBackend, Path],
    onnx_exports: dict[TrackerBackend, Path],
) -> None:
    onnx: ObjectTrackerSettings = exported_settings(backend, onnx_exports[backend], RuntimeKind.ONNX)
    pytorch: ObjectTrackerSettings = settings_of(backend, tracker_checkpoints[backend])
    frames = noise_frames(FRAME_COUNT)
    prompt: ObjectPrompt = added_prompt_of(backend)
    tracked: list[TrackedFrame] = track_offline(onnx.build().start_session(frames), prompt)
    assert_same_frames(tracked, track_offline(pytorch.build().start_session(frames), prompt), TOLERANCE)
    assert all(frame.masks.any() for frame in tracked)
    streamed: list[TrackedFrame] = track_stream(onnx.build().start_stream(), frames)
    assert_same_frames(streamed, track_stream(pytorch.build().start_stream(), frames), TOLERANCE)


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_triton_tracking_matches_pytorch(
    monkeypatch: pytest.MonkeyPatch,
    tracker_checkpoints: dict[TrackerBackend, Path],
    triton_export: Path,
    protocol: TritonProtocol,
) -> None:
    server: InProcessTritonServer = serve(monkeypatch, triton_export, protocol)
    exported: ObjectTrackerSettings = exported_settings(TrackerBackend.SAM2, triton_export, RuntimeKind.TRITON)
    settings: ObjectTrackerSettings = dataclasses.replace(
        exported, execution=dataclasses.replace(exported.execution, triton_protocol=protocol)
    )
    frames = noise_frames(FRAME_COUNT)
    tracked: list[TrackedFrame] = track_offline(settings.build().start_session(frames), MASK_PROMPT)
    pytorch: ObjectTrackerSettings = settings_of(TrackerBackend.SAM2, tracker_checkpoints[TrackerBackend.SAM2])
    assert_same_frames(tracked, track_offline(pytorch.build().start_session(frames), MASK_PROMPT), TOLERANCE)
    graphs: tuple[str, ...] = (
        "vision",
        "single_mask_decoder",
        "multi_mask_decoder",
        "memory_attention",
        "memory_encoder",
    )
    assert {f"{TRITON_PREFIX}_{graph}" for graph in graphs} == set(server.requests)


def test_triton_export_serves_every_graph_without_server_batching(
    tracker_checkpoints: dict[TrackerBackend, Path], tmp_path: Path
) -> None:
    TrackerOnnxExporter().export(
        settings_of(TrackerBackend.SAM2, tracker_checkpoints[TrackerBackend.SAM2]),
        tmp_path,
        OnnxExportSettings(
            runtime=RuntimeKind.TRITON,
            triton_model=TritonModelConfig(max_batch_size=4, tensorrt_precision=Precision.FLOAT16),
        ),
    )
    manifest: TrackerExportManifest = TrackerExportManifest.read(tmp_path)
    assert manifest.runtime is RuntimeKind.TRITON
    assert manifest.vision == f"{tracker_checkpoints[TrackerBackend.SAM2].name}_vision"
    for graph in (
        manifest.vision,
        manifest.single_mask_decoder,
        manifest.multi_mask_decoder,
        manifest.memory_attention,
        manifest.memory_encoder,
    ):
        config: str = (tmp_path / "model_repository" / graph / "config.pbtxt").read_text(encoding="utf-8")
        assert "max_batch_size: 0" in config
        assert 'value: "FP16"' in config


def test_exports_load_with_their_own_runtime_only(
    onnx_exports: dict[TrackerBackend, Path], triton_export: Path
) -> None:
    with pytest.raises(ValueError, match="exported for runtime onnx, not triton"):
        exported_settings(TrackerBackend.SAM2, onnx_exports[TrackerBackend.SAM2], RuntimeKind.TRITON).build()
    with pytest.raises(ValueError, match="exported for runtime triton, not onnx"):
        exported_settings(TrackerBackend.SAM2, triton_export, RuntimeKind.ONNX).build()
    with pytest.raises(ValueError, match="is a .sam2_video. checkpoint"):
        exported_settings(TrackerBackend.EDGETAM, onnx_exports[TrackerBackend.SAM2], RuntimeKind.ONNX).build()
    with pytest.raises(ValueError, match="settings.build"):
        MemoryObjectTracker(exported_settings(TrackerBackend.SAM2, onnx_exports[TrackerBackend.SAM2], RuntimeKind.ONNX))


def test_only_pytorch_checkpoints_are_exported(tracker_checkpoints: dict[TrackerBackend, Path], tmp_path: Path) -> None:
    settings: ObjectTrackerSettings = settings_of(TrackerBackend.SAM2, tracker_checkpoints[TrackerBackend.SAM2])
    with pytest.raises(ValueError, match="runtime pytorch"):
        TrackerOnnxExporter().export(
            dataclasses.replace(settings, execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX)),
            tmp_path / "onnx",
        )
    assert not (tmp_path / "onnx").exists()
    with pytest.raises(ValueError, match="needs precision float32"):
        dataclasses.replace(
            settings,
            execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX, precision=Precision.FLOAT16),
        )
