import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from image_container import BinaryImage
from inference_engine.testing import InProcessTritonServer
from PIL import Image
from triton_serving import URL, serve

from open_vocabulary_segmentation import (
    Device,
    MaskOutput,
    ObjectAppearance,
    ObjectPrompt,
    ObjectSegmentationResult,
    OnnxAccelerator,
    OnnxExportSettings,
    OnnxRuntimeOptions,
    Precision,
    PromptableBackend,
    PromptableSegmenter,
    PromptableSegmenterSettings,
    RuntimeKind,
    RuntimeSettings,
    TritonModelConfig,
    TritonProtocol,
)
from open_vocabulary_segmentation.backends.mask_decoder.export import (
    PromptableExportManifest,
    PromptableSegmenterOnnxExporter,
)
from open_vocabulary_segmentation.backends.mask_decoder.export.source import PromptableExportSource
from open_vocabulary_segmentation.object_prompt import MaskLogits

BACKENDS: list[PromptableBackend] = [
    PromptableBackend.SAM,
    PromptableBackend.SAM2,
    PromptableBackend.EDGETAM,
    PromptableBackend.SAM3,
]
RANDOM: np.random.Generator = np.random.default_rng(7)
IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (50, 70, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (64, 64, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (70, 44, 3), dtype=np.uint8)),
]
PROMPTS: list[ObjectPrompt] = [
    ObjectPrompt.from_coordinates(positive_points=[(10.0, 12.0)]),
    ObjectPrompt.from_coordinates(positive_points=[(30.0, 20.0)]),
    ObjectPrompt.from_coordinates(box_xyxy=(4.0, 6.0, 30.0, 40.0)),
    ObjectPrompt.from_coordinates(
        positive_points=[(10.0, 12.0), (5.0, 5.0), (30.0, 30.0)], negative_points=[(40.0, 40.0)]
    ),
    ObjectPrompt.from_coordinates(
        positive_points=[(20.0, 20.0)], negative_points=[(5.0, 30.0)], box_xyxy=(8, 8, 40, 40)
    ),
]
REGION: tuple[slice, slice] = (slice(8, 30), slice(10, 40))
# Relative tolerance: float32 ONNX Runtime kernels differ from PyTorch's in the last bits.
TOLERANCE: float = 1e-4


def torch_settings(checkpoint: Path, backend: PromptableBackend) -> PromptableSegmenterSettings:
    return PromptableSegmenterSettings(
        backend=backend,
        weights_path=str(checkpoint),
        execution=RuntimeSettings(batch_size=2, device=Device.CPU),
        decode_batch_size=2,
    )


def exported_settings(
    settings: PromptableSegmenterSettings, directory: Path, runtime: RuntimeKind
) -> PromptableSegmenterSettings:
    return dataclasses.replace(
        settings,
        weights_path=str(directory),
        execution=dataclasses.replace(settings.execution, runtime=runtime, triton_url=URL),
    )


def of_mask(mask_logits: MaskLogits | None) -> MaskLogits:
    assert mask_logits is not None, "SAM-family segmenters return the logits of every mask"
    return mask_logits


@dataclass(frozen=True)
class Guidance:
    """Mask logits and appearance of one image, made once by the PyTorch segmenter and given to every runtime."""

    refinement: MaskLogits
    appearance: ObjectAppearance


def guidance_of(segmenter: PromptableSegmenter) -> list[Guidance]:
    guidance: list[Guidance] = []
    for encoding in segmenter.encode_images(IMAGES):
        first: ObjectSegmentationResult = segmenter.segment(encoding, PROMPTS[:1], MaskOutput.SINGLE)
        region: np.ndarray = np.zeros((encoding.image_size.height, encoding.image_size.width), dtype=np.bool_)
        region[REGION] = True
        guidance.append(
            Guidance(
                refinement=of_mask(first.mask_logits[0]),
                appearance=segmenter.learn_appearance(encoding, BinaryImage(value=region)),
            )
        )
    return guidance


def segment_everything(segmenter: PromptableSegmenter, guidance: list[Guidance]) -> list[ObjectSegmentationResult]:
    """
    Results of every prompt kind over a mini-batch of images, masks and appearances included.

    Every runtime gets the same masks and appearances, so each result is one decoder pass from equal inputs; feeding
    a runtime its own masks would compound the float32 differences of earlier passes. ``locate`` is left out: its
    argmin and argmax may move by a pixel between runtimes on near-ties.
    """
    results: list[ObjectSegmentationResult] = []
    for encoding, image_guidance in zip(segmenter.encode_images(IMAGES), guidance, strict=True):
        for mask_output in (MaskOutput.SINGLE, MaskOutput.ALL_CANDIDATES):
            results.append(segmenter.segment(encoding, PROMPTS, mask_output))
        guided: list[ObjectPrompt] = [
            ObjectPrompt.from_coordinates(positive_points=[(10.0, 12.0)], mask=image_guidance.refinement),
            ObjectPrompt.from_coordinates(positive_points=[(15.0, 15.0)], appearance=image_guidance.appearance),
            ObjectPrompt.from_coordinates(positive_points=[(35.0, 25.0)], appearance=image_guidance.appearance),
        ]
        results.append(segmenter.segment(encoding, guided, MaskOutput.SINGLE))
    return results


def assert_same_segmentations(
    results: list[ObjectSegmentationResult], expected: list[ObjectSegmentationResult]
) -> None:
    for result, expected_result in zip(results, expected, strict=True):
        assert result.prompt_indices.tolist() == expected_result.prompt_indices.tolist()
        logits: np.ndarray = np.stack([of_mask(mask_logits).logits for mask_logits in result.mask_logits])
        expected_logits: np.ndarray = np.stack(
            [of_mask(mask_logits).logits for mask_logits in expected_result.mask_logits]
        )
        scale: float = float(np.abs(expected_logits).max())
        np.testing.assert_allclose(logits, expected_logits, rtol=TOLERANCE, atol=TOLERANCE * scale)
        np.testing.assert_allclose(result.scores, expected_result.scores, atol=TOLERANCE)


@pytest.fixture(scope="module", params=BACKENDS, ids=[backend.value for backend in BACKENDS])
def backend(request: pytest.FixtureRequest) -> PromptableBackend:
    value: object = request.param
    assert isinstance(value, PromptableBackend)
    return value


@pytest.fixture(scope="module")
def guidance(sam_checkpoints: dict[PromptableBackend, Path], backend: PromptableBackend) -> list[Guidance]:
    return guidance_of(torch_settings(sam_checkpoints[backend], backend).build())


@pytest.fixture(scope="module")
def expected_results(
    sam_checkpoints: dict[PromptableBackend, Path], backend: PromptableBackend, guidance: list[Guidance]
) -> list[ObjectSegmentationResult]:
    return segment_everything(torch_settings(sam_checkpoints[backend], backend).build(), guidance)


@pytest.fixture(scope="module")
def onnx_export(
    sam_checkpoints: dict[PromptableBackend, Path], backend: PromptableBackend, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    directory: Path = tmp_path_factory.mktemp(f"{backend.value}_onnx")
    PromptableSegmenterOnnxExporter().export(torch_settings(sam_checkpoints[backend], backend), directory)
    return directory


@pytest.fixture(scope="module")
def triton_export(
    sam_checkpoints: dict[PromptableBackend, Path], backend: PromptableBackend, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    directory: Path = tmp_path_factory.mktemp(f"{backend.value}_triton")
    PromptableSegmenterOnnxExporter().export(
        torch_settings(sam_checkpoints[backend], backend),
        directory,
        OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="segmenter"),
    )
    return directory


def test_onnx_export_writes_the_three_graphs_the_processor_and_the_manifest(
    sam_checkpoints: dict[PromptableBackend, Path], backend: PromptableBackend, onnx_export: Path
) -> None:
    manifest: PromptableExportManifest = PromptableExportManifest.read(onnx_export)
    assert manifest.backend is backend
    assert manifest.source_weights_path == str(sam_checkpoints[backend])
    assert manifest.runtime is RuntimeKind.ONNX
    assert (manifest.image_encoder, manifest.single_mask_decoder, manifest.multi_mask_decoder) == (
        "image_encoder.onnx",
        "single_mask_decoder.onnx",
        "multi_mask_decoder.onnx",
    )
    for name in (
        manifest.image_encoder,
        manifest.single_mask_decoder,
        manifest.multi_mask_decoder,
        "processor_config.json",
    ):
        assert (onnx_export / name).is_file()


def test_onnx_segmenter_matches_the_pytorch_segmenter(
    sam_checkpoints: dict[PromptableBackend, Path],
    backend: PromptableBackend,
    onnx_export: Path,
    guidance: list[Guidance],
    expected_results: list[ObjectSegmentationResult],
) -> None:
    exported: PromptableSegmenterSettings = exported_settings(
        torch_settings(sam_checkpoints[backend], backend), onnx_export, RuntimeKind.ONNX
    )
    settings: PromptableSegmenterSettings = dataclasses.replace(
        exported,
        execution=dataclasses.replace(
            exported.execution, onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU)
        ),
    )
    segmenter: PromptableSegmenter = settings.build()
    assert segmenter.source_weights_path == str(sam_checkpoints[backend])
    assert_same_segmentations(segment_everything(segmenter, guidance), expected_results)


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_triton_segmenter_matches_the_pytorch_segmenter(
    monkeypatch: pytest.MonkeyPatch,
    sam_checkpoints: dict[PromptableBackend, Path],
    backend: PromptableBackend,
    triton_export: Path,
    guidance: list[Guidance],
    expected_results: list[ObjectSegmentationResult],
    protocol: TritonProtocol,
) -> None:
    server: InProcessTritonServer = serve(monkeypatch, triton_export, protocol)
    exported: PromptableSegmenterSettings = exported_settings(
        torch_settings(sam_checkpoints[backend], backend), triton_export, RuntimeKind.TRITON
    )
    settings: PromptableSegmenterSettings = dataclasses.replace(
        exported, execution=dataclasses.replace(exported.execution, triton_protocol=protocol)
    )
    assert_same_segmentations(segment_everything(settings.build(), guidance), expected_results)
    assert set(server.requests) == {
        "segmenter_image_encoder",
        "segmenter_single_mask_decoder",
        "segmenter_multi_mask_decoder",
    }


def test_triton_export_serves_the_decoders_without_server_batching(
    sam_checkpoints: dict[PromptableBackend, Path], tmp_path: Path
) -> None:
    PromptableSegmenterOnnxExporter().export(
        torch_settings(sam_checkpoints[PromptableBackend.SAM2], PromptableBackend.SAM2),
        tmp_path,
        OnnxExportSettings(
            runtime=RuntimeKind.TRITON,
            triton_model=TritonModelConfig(max_batch_size=4, tensorrt_precision=Precision.FLOAT16),
        ),
    )
    manifest: PromptableExportManifest = PromptableExportManifest.read(tmp_path)
    prefix: str = sam_checkpoints[PromptableBackend.SAM2].name
    assert manifest.runtime is RuntimeKind.TRITON
    assert manifest.image_encoder == f"{prefix}_{PromptableExportSource.IMAGE_ENCODER_ROLE}"
    repository: Path = tmp_path / PromptableExportManifest.TRITON_REPOSITORY_DIRECTORY
    assert sorted(path.name for path in repository.iterdir()) == [
        f"{prefix}_image_encoder",
        f"{prefix}_multi_mask_decoder",
        f"{prefix}_single_mask_decoder",
    ]

    def config_of(name: str) -> str:
        return (repository / name / "config.pbtxt").read_text(encoding="utf-8")

    assert "max_batch_size: 4" in config_of(manifest.image_encoder)
    for decoder in (manifest.single_mask_decoder, manifest.multi_mask_decoder):
        assert "max_batch_size: 0" in config_of(decoder)
        assert 'value: "FP16"' in config_of(decoder)


def test_exports_load_with_their_own_runtime_and_backend_only(
    monkeypatch: pytest.MonkeyPatch, sam_checkpoints: dict[PromptableBackend, Path], tmp_path: Path
) -> None:
    settings: PromptableSegmenterSettings = torch_settings(
        sam_checkpoints[PromptableBackend.SAM2], PromptableBackend.SAM2
    )
    PromptableSegmenterOnnxExporter().export(settings, tmp_path / "onnx")
    PromptableSegmenterOnnxExporter().export(
        settings, tmp_path / "triton", OnnxExportSettings(runtime=RuntimeKind.TRITON)
    )
    with pytest.raises(ValueError, match="exported for runtime triton, not onnx"):
        exported_settings(settings, tmp_path / "triton", RuntimeKind.ONNX).build()
    serve(monkeypatch, tmp_path / "onnx", TritonProtocol.HTTP)
    with pytest.raises(ValueError, match="exported for runtime onnx, not triton"):
        exported_settings(settings, tmp_path / "onnx", RuntimeKind.TRITON).build()
    other_backend: PromptableSegmenterSettings = dataclasses.replace(
        exported_settings(settings, tmp_path / "onnx", RuntimeKind.ONNX), backend=PromptableBackend.EDGETAM
    )
    with pytest.raises(ValueError, match="exported from a sam2 checkpoint"):
        other_backend.build()


def test_only_sam_family_checkpoints_loaded_with_pytorch_are_exported(
    sam_checkpoints: dict[PromptableBackend, Path], tmp_path: Path
) -> None:
    settings: PromptableSegmenterSettings = torch_settings(
        sam_checkpoints[PromptableBackend.SAM], PromptableBackend.SAM
    )
    with pytest.raises(ValueError, match="cannot be exported"):
        PromptableSegmenterOnnxExporter().export(
            dataclasses.replace(settings, backend=PromptableBackend.FLORENCE2), tmp_path / "unsupported"
        )
    with pytest.raises(ValueError, match="with runtime pytorch"):
        PromptableSegmenterOnnxExporter().export(
            dataclasses.replace(settings, execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX)),
            tmp_path / "exported",
        )
    assert not (tmp_path / "unsupported").exists()
    assert not (tmp_path / "exported").exists()


def test_settings_check_the_exported_graph_options(sam_checkpoints: dict[PromptableBackend, Path]) -> None:
    settings: PromptableSegmenterSettings = torch_settings(
        sam_checkpoints[PromptableBackend.SAM], PromptableBackend.SAM
    )
    with pytest.raises(ValueError, match="needs precision float32"):
        dataclasses.replace(
            settings,
            execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX, precision=Precision.BFLOAT16),
        )
    with pytest.raises(ValueError, match="triton_url"):
        dataclasses.replace(settings, execution=dataclasses.replace(settings.execution, triton_url=" "))
    with pytest.raises(ValueError, match="accelerator coreml cannot run on device cpu"):
        dataclasses.replace(
            settings,
            execution=dataclasses.replace(
                settings.execution,
                runtime=RuntimeKind.ONNX,
                onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.COREML),
            ),
        )
