import shutil
from pathlib import Path

import pytest
import torch
from model_loader.transformers import TransformersLoader

from open_vocabulary_segmentation import (
    ConceptTrackerSettings,
    Device,
    ObjectTrackerSettings,
    PromptableBackend,
    PromptableSegmenterSettings,
    RuntimeSettings,
    SegmentationThresholds,
    SegmenterBackend,
    SegmenterSettings,
    TrackerBackend,
)

type CheckpointSettings = (
    SegmenterSettings | PromptableSegmenterSettings | ObjectTrackerSettings | ConceptTrackerSettings
)

EXECUTION: RuntimeSettings = RuntimeSettings(device=Device.CPU)


def every_settings(weights_path: str) -> list[CheckpointSettings]:
    return [
        SegmenterSettings(
            backend=SegmenterBackend.SAM3,
            weights_path=weights_path,
            thresholds=SegmentationThresholds(confidence_threshold=0.0, nms_iou_threshold=None),
            execution=EXECUTION,
        ),
        PromptableSegmenterSettings(backend=PromptableBackend.SAM3, weights_path=weights_path, execution=EXECUTION),
        ObjectTrackerSettings(backend=TrackerBackend.SAM3, weights_path=weights_path, execution=EXECUTION),
        ConceptTrackerSettings(weights_path=weights_path, execution=EXECUTION),
    ]


def pickle_only_checkpoint(checkpoint: Path, directory: Path) -> str:
    shutil.copytree(checkpoint, directory, ignore=shutil.ignore_patterns("*.safetensors"))
    torch.save({}, directory / "pytorch_model.bin")
    return str(directory)


def assert_refused(settings: CheckpointSettings) -> None:
    with pytest.raises(OSError, match="safetensors"):
        settings.build()


def test_folder_is_read_without_the_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    for settings in every_settings(str(tmp_path)):
        loader: TransformersLoader = settings.checkpoint_loader()
        assert loader.location == str(tmp_path)
        assert loader.keywords["local_files_only"]
        assert loader.keywords["token"] is False
        assert not loader.is_pickle_allowed


def test_repository_is_read_with_the_token_of_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    for settings in every_settings("facebook/sam3"):
        loader: TransformersLoader = settings.checkpoint_loader()
        assert loader.location == "facebook/sam3"
        assert not loader.keywords["local_files_only"]
        assert loader.keywords["token"] == "hf_test"
        assert not loader.is_pickle_allowed


@pytest.mark.parametrize(
    "backend", [backend for backend in PromptableBackend if backend is not PromptableBackend.FLORENCE2]
)
def test_promptable_segmenter_refuses_pickled_weights(
    sam_checkpoints: dict[PromptableBackend, Path], tmp_path: Path, backend: PromptableBackend
) -> None:
    weights_path: str = pickle_only_checkpoint(sam_checkpoints[backend], tmp_path / "pickle")
    assert_refused(PromptableSegmenterSettings(backend=backend, weights_path=weights_path, execution=EXECUTION))


@pytest.mark.parametrize("backend", list(TrackerBackend))
def test_object_tracker_refuses_pickled_weights(
    tracker_checkpoints: dict[TrackerBackend, Path], tmp_path: Path, backend: TrackerBackend
) -> None:
    weights_path: str = pickle_only_checkpoint(tracker_checkpoints[backend], tmp_path / "pickle")
    assert_refused(ObjectTrackerSettings(backend=backend, weights_path=weights_path, execution=EXECUTION))


def test_sam3_refuses_pickled_weights(
    sam3_concept_checkpoint: Path, sam3_video_checkpoint: Path, tmp_path: Path
) -> None:
    assert_refused(every_settings(pickle_only_checkpoint(sam3_concept_checkpoint, tmp_path / "concept"))[0])
    assert_refused(
        ConceptTrackerSettings(
            weights_path=pickle_only_checkpoint(sam3_video_checkpoint, tmp_path / "video"), execution=EXECUTION
        )
    )
