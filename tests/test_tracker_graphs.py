from dataclasses import fields
from pathlib import Path

import pytest
from inference_engine import Device, GraphRuntime, Precision, TorchRuntime
from open_vocabulary_detector import ImageSize
from PIL import Image
from recording_graph import RecordingGraph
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

from open_vocabulary_segmentation import (
    ObjectPrompt,
    ObjectTrackerSettings,
    TrackedFrame,
    TrackerBackend,
    TrackingSession,
)
from open_vocabulary_segmentation.backends.memory_tracker import (
    MemoryObjectTracker,
    MemoryTrackingSession,
)
from open_vocabulary_segmentation.backends.memory_tracker.graphs import MemoryTrackerModules, MemoryTrackerTowers


def plain_session(backend: TrackerBackend, checkpoint: Path, frames: list[Image.Image] | None) -> TrackingSession:
    """Session of the ``transformers`` model itself, without graphs."""
    runtime: TorchRuntime = TorchRuntime(Device.CPU, Precision.FLOAT32)
    settings: ObjectTrackerSettings = settings_of(backend, checkpoint)
    model, processor = MemoryObjectTracker.load_model(settings)
    runtime.prepare_model(model)
    return MemoryTrackingSession(
        model=model,
        processor=processor,
        inference_session=processor.init_video_session(
            video=frames, inference_device=runtime.device, dtype=runtime.dtype
        )
        if frames is not None
        else processor.init_video_session(inference_device=runtime.device, dtype=runtime.dtype),
        runtime=runtime,
        image_size=None if frames is None else ImageSize.from_image(frames[0]),
        frame_count=0 if frames is None else len(frames),
        conditioning_frame_limit=settings.stream_conditioning_frame_limit,
    )


def recorded_tracker(
    backend: TrackerBackend, checkpoint: Path
) -> tuple[MemoryObjectTracker, dict[str, RecordingGraph]]:
    model, _ = MemoryObjectTracker.load_model(settings_of(backend, checkpoint))
    towers: MemoryTrackerTowers = MemoryTrackerModules.of(model).to_towers(TorchRuntime(Device.CPU, Precision.FLOAT32))
    recordings: dict[str, RecordingGraph] = {
        field.name: RecordingGraph(getattr(towers, field.name)) for field in fields(MemoryTrackerTowers)
    }
    recorded: MemoryTrackerTowers = MemoryTrackerTowers(**recordings)
    return MemoryObjectTracker(settings_of(backend, checkpoint), recorded), recordings


# The mask-as-output path of the transformers EdgeTAM video model returns object score logits of another shape than
# its decoder path, so a frame with a mask-prompted object and other objects fails to concatenate them, graphs or not.
EDGETAM_MASK_FAILURE: pytest.MarkDecorator = pytest.mark.xfail(
    raises=RuntimeError, strict=True, reason="transformers EdgeTAM video mixes object score shapes"
)


def assert_offline_tracking_matches(
    backend: TrackerBackend, checkpoint: Path, added_prompt: ObjectPrompt
) -> dict[str, RecordingGraph]:
    frames: list[Image.Image] = noise_frames(FRAME_COUNT)
    tracker, recordings = recorded_tracker(backend, checkpoint)
    actual: list[TrackedFrame] = track_offline(tracker.start_session(frames), added_prompt)
    expected: list[TrackedFrame] = track_offline(plain_session(backend, checkpoint, frames), added_prompt)
    assert_same_frames(actual, expected)
    assert all(frame.masks.any() for frame in actual)
    return recordings


@pytest.mark.parametrize("backend", list(TrackerBackend))
def test_offline_tracking_on_graphs_matches_the_transformers_model(
    backend: TrackerBackend, tracker_checkpoints: dict[TrackerBackend, Path]
) -> None:
    recordings: dict[str, RecordingGraph] = assert_offline_tracking_matches(
        backend, tracker_checkpoints[backend], BOX_PROMPT
    )
    assert {name for name, recording in recordings.items() if recording.calls} == set(recordings)


@pytest.mark.parametrize(
    "backend",
    [TrackerBackend.SAM2, TrackerBackend.SAM3, pytest.param(TrackerBackend.EDGETAM, marks=EDGETAM_MASK_FAILURE)],
)
def test_mask_prompts_on_graphs_match_the_transformers_model(
    backend: TrackerBackend, tracker_checkpoints: dict[TrackerBackend, Path]
) -> None:
    assert_offline_tracking_matches(backend, tracker_checkpoints[backend], MASK_PROMPT)


@pytest.mark.parametrize("backend", list(TrackerBackend))
def test_streaming_on_graphs_matches_the_transformers_model(
    backend: TrackerBackend, tracker_checkpoints: dict[TrackerBackend, Path]
) -> None:
    frames: list[Image.Image] = noise_frames(FRAME_COUNT)
    tracker: MemoryObjectTracker = MemoryObjectTracker(settings_of(backend, tracker_checkpoints[backend]))
    actual: list[TrackedFrame] = track_stream(tracker.start_stream(), frames)
    expected: list[TrackedFrame] = track_stream(plain_session(backend, tracker_checkpoints[backend], None), frames)
    assert_same_frames(actual, expected)


def test_memory_attention_takes_whole_memory_frames(tracker_checkpoints: dict[TrackerBackend, Path]) -> None:
    tracker, recordings = recorded_tracker(TrackerBackend.SAM2, tracker_checkpoints[TrackerBackend.SAM2])
    track_offline(tracker.start_session(noise_frames(FRAME_COUNT)), BOX_PROMPT)
    for inputs, _ in recordings["memory_attention"].calls:
        frame_count, token_count, batch_size, channels = inputs["spatial_memory"].shape
        assert token_count == inputs["vision_features"].shape[0]
        assert inputs["spatial_memory_position"].shape == (frame_count, token_count, batch_size, channels)
        assert inputs["object_pointers"].shape[1:] == (batch_size, channels)
    frame_counts: set[int] = {inputs["spatial_memory"].shape[0] for inputs, _ in recordings["memory_attention"].calls}
    assert len(frame_counts) > 1


def test_towers_require_every_image_feature(tracker_checkpoints: dict[TrackerBackend, Path]) -> None:
    model, _ = MemoryObjectTracker.load_model(
        settings_of(TrackerBackend.SAM2, tracker_checkpoints[TrackerBackend.SAM2])
    )
    towers: MemoryTrackerTowers = MemoryTrackerModules.of(model).to_towers(TorchRuntime(Device.CPU, Precision.FLOAT32))
    decoder: GraphRuntime = towers.single_mask_decoder
    with pytest.raises(ValueError, match="every image feature"):
        MemoryTrackerTowers(
            vision=decoder,
            single_mask_decoder=decoder,
            multi_mask_decoder=decoder,
            memory_attention=towers.memory_attention,
            memory_encoder=towers.memory_encoder,
        )
