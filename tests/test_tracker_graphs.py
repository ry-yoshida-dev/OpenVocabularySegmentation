from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
from image_container import BinaryImage
from inference_engine import Device, GraphRuntime, Precision, TorchRuntime
from open_vocabulary_detector import ImageSize
from PIL import Image
from recording_graph import RecordingGraph

from open_vocabulary_segmentation import (
    ObjectPrompt,
    ObjectTrackerSettings,
    PropagationDirection,
    TrackedFrame,
    TrackerBackend,
    TrackingSession,
)
from open_vocabulary_segmentation.backends.memory_tracker import (
    MemoryObjectTracker,
    MemoryTrackingSession,
)
from open_vocabulary_segmentation.backends.memory_tracker.graphs import MemoryTrackerModules, MemoryTrackerTowers

FRAME_SIZE: tuple[int, int] = (64, 48)
FRAME_COUNT: int = 6


def noise_frames(count: int) -> list[Image.Image]:
    generator: np.random.Generator = np.random.default_rng(0)
    return [
        Image.fromarray(generator.integers(0, 255, (FRAME_SIZE[1], FRAME_SIZE[0], 3), dtype=np.uint8))
        for _ in range(count)
    ]


def box_mask(x_min: int, y_min: int, x_max: int, y_max: int) -> BinaryImage:
    mask: np.ndarray = np.zeros((FRAME_SIZE[1], FRAME_SIZE[0]), dtype=np.bool_)
    mask[y_min:y_max, x_min:x_max] = True
    return BinaryImage(value=mask)


def settings_of(backend: TrackerBackend, checkpoint: Path) -> ObjectTrackerSettings:
    return ObjectTrackerSettings(backend=backend, weights_path=str(checkpoint), device=Device.CPU)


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


def track_offline(session: TrackingSession, added_prompt: ObjectPrompt) -> list[TrackedFrame]:
    tracked: list[TrackedFrame] = [
        session.prompt_objects(
            0,
            {
                1: ObjectPrompt.from_coordinates(positive_points=[(12.0, 10.0)]),
                2: ObjectPrompt.from_coordinates(box_xyxy=(30.0, 20.0, 60.0, 44.0)),
            },
        )
    ]
    tracked.extend(session.propagate())
    tracked.append(session.prompt_object(3, 3, added_prompt))
    tracked.extend(session.propagate(PropagationDirection.BIDIRECTIONAL))
    return tracked


def track_stream(session: TrackingSession, frames: list[Image.Image]) -> list[TrackedFrame]:
    tracked: list[TrackedFrame] = [
        session.track_next(frames[0], {1: ObjectPrompt.from_coordinates(positive_points=[(12.0, 10.0)])})
    ]
    tracked.extend(session.track_next(frame) for frame in frames[1:3])
    tracked.append(session.track_next(frames[3], {2: ObjectPrompt.from_coordinates(box_xyxy=(30.0, 20.0, 60.0, 44.0))}))
    tracked.extend(session.track_next(frame) for frame in frames[4:])
    return tracked


def assert_same_frames(actual: list[TrackedFrame], expected: list[TrackedFrame]) -> None:
    assert len(actual) == len(expected)
    for actual_frame, expected_frame in zip(actual, expected, strict=True):
        assert actual_frame.frame_index == expected_frame.frame_index
        np.testing.assert_array_equal(actual_frame.object_ids, expected_frame.object_ids)
        np.testing.assert_array_equal(actual_frame.masks, expected_frame.masks)
        np.testing.assert_allclose(actual_frame.presence_scores, expected_frame.presence_scores, atol=1e-6)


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


BOX_PROMPT: ObjectPrompt = ObjectPrompt.from_coordinates(box_xyxy=(4.0, 24.0, 28.0, 46.0))
MASK_PROMPT: ObjectPrompt = ObjectPrompt(mask=box_mask(4, 24, 28, 46))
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
