from dataclasses import fields
from pathlib import Path

import pytest
from image_tools import ImageSize
from inference_engine import Device, ModelRuntime, Precision, TorchDevicePlacement
from local_checkpoint import checkpoint_of
from PIL import Image
from recording_runtime import RecordingRuntime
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
    ObjectTracker,
    ObjectTrackerBackend,
    ObjectTrackerLoader,
    ObjectTrackerSettings,
    ObjectTrackingSession,
    TrackedFrame,
)
from open_vocabulary_segmentation.backends.sam.memory_tracker import (
    MemoryObjectTracker,
    MemoryTrackingSession,
)
from open_vocabulary_segmentation.backends.sam.memory_tracker.parts import MemoryTrackerParts
from open_vocabulary_segmentation.loading.checkpoint import Checkpoint


def plain_session(
    backend: ObjectTrackerBackend, checkpoint: Path, frames: list[Image.Image] | None
) -> ObjectTrackingSession:
    """Session of the ``transformers`` model itself, without parts."""
    device_placement: TorchDevicePlacement = TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
    settings: ObjectTrackerSettings = settings_of(backend, checkpoint)
    model, processor = MemoryObjectTracker.load_model(backend, checkpoint_of(checkpoint))
    device_placement.prepare_model(model)
    return MemoryTrackingSession(
        model=model,
        processor=processor,
        inference_session=processor.init_video_session(
            video=frames, inference_device=device_placement.device, dtype=device_placement.dtype
        )
        if frames is not None
        else processor.init_video_session(inference_device=device_placement.device, dtype=device_placement.dtype),
        device_placement=device_placement,
        image_size=None if frames is None else ImageSize.from_image(frames[0]),
        frame_count=0 if frames is None else len(frames),
        conditioning_frame_limit=settings.stream_conditioning_frame_limit,
    )


def recorded_tracker(
    backend: ObjectTrackerBackend, checkpoint: Path
) -> tuple[MemoryObjectTracker, dict[str, RecordingRuntime]]:
    device_placement: TorchDevicePlacement = TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
    located: Checkpoint = checkpoint_of(checkpoint)
    model, processor = MemoryObjectTracker.load_model(backend, located)
    device_placement.prepare_model(model)
    parts: MemoryTrackerParts[ModelRuntime] = MemoryTrackerParts.modules_of(model).to_runtime(device_placement)
    recordings: dict[str, RecordingRuntime] = {
        field.name: RecordingRuntime(getattr(parts, field.name)) for field in fields(MemoryTrackerParts)
    }
    recorded: MemoryTrackerParts[ModelRuntime] = MemoryTrackerParts(**recordings)
    recorded.install(model)
    return MemoryObjectTracker(
        settings=settings_of(backend, checkpoint),
        license=located.license,
        model=model,
        processor=processor,
        device_placement=device_placement,
    ), recordings


# The mask-as-output path of the transformers EdgeTAM video model returns object score logits of another shape than
# its decoder path, so a frame with a mask-prompted object and other objects fails to concatenate them, parts or not.
EDGETAM_MASK_FAILURE: pytest.MarkDecorator = pytest.mark.xfail(
    raises=RuntimeError, strict=True, reason="transformers EdgeTAM video mixes object score shapes"
)


def assert_offline_tracking_matches(
    backend: ObjectTrackerBackend, checkpoint: Path, added_prompt: ObjectPrompt
) -> dict[str, RecordingRuntime]:
    frames: list[Image.Image] = noise_frames(FRAME_COUNT)
    tracker, recordings = recorded_tracker(backend, checkpoint)
    actual: list[TrackedFrame] = track_offline(tracker.start_session(frames), added_prompt)
    expected: list[TrackedFrame] = track_offline(plain_session(backend, checkpoint, frames), added_prompt)
    assert_same_frames(actual, expected)
    assert all(frame.masks.any() for frame in actual)
    return recordings


@pytest.mark.parametrize("backend", list(ObjectTrackerBackend))
def test_offline_tracking_on_parts_matches_the_transformers_model(
    backend: ObjectTrackerBackend, tracker_checkpoints: dict[ObjectTrackerBackend, Path]
) -> None:
    recordings: dict[str, RecordingRuntime] = assert_offline_tracking_matches(
        backend, tracker_checkpoints[backend], BOX_PROMPT
    )
    assert {name for name, recording in recordings.items() if recording.calls} == set(recordings)


@pytest.mark.parametrize(
    "backend",
    [
        ObjectTrackerBackend.SAM2,
        ObjectTrackerBackend.SAM3,
        pytest.param(ObjectTrackerBackend.EDGETAM, marks=EDGETAM_MASK_FAILURE),
    ],
)
def test_mask_prompts_on_parts_match_the_transformers_model(
    backend: ObjectTrackerBackend, tracker_checkpoints: dict[ObjectTrackerBackend, Path]
) -> None:
    assert_offline_tracking_matches(backend, tracker_checkpoints[backend], MASK_PROMPT)


@pytest.mark.parametrize("backend", list(ObjectTrackerBackend))
def test_streaming_on_parts_matches_the_transformers_model(
    backend: ObjectTrackerBackend, tracker_checkpoints: dict[ObjectTrackerBackend, Path]
) -> None:
    frames: list[Image.Image] = noise_frames(FRAME_COUNT)
    tracker: ObjectTracker = ObjectTrackerLoader.load(settings_of(backend, tracker_checkpoints[backend]))
    actual: list[TrackedFrame] = track_stream(tracker.start_stream(), frames)
    expected: list[TrackedFrame] = track_stream(plain_session(backend, tracker_checkpoints[backend], None), frames)
    assert_same_frames(actual, expected)


def test_memory_attention_takes_whole_memory_frames(tracker_checkpoints: dict[ObjectTrackerBackend, Path]) -> None:
    tracker, recordings = recorded_tracker(ObjectTrackerBackend.SAM2, tracker_checkpoints[ObjectTrackerBackend.SAM2])
    track_offline(tracker.start_session(noise_frames(FRAME_COUNT)), BOX_PROMPT)
    for inputs, _ in recordings["memory_attention"].calls:
        frame_count, token_count, batch_size, channels = inputs["spatial_memory"].shape
        assert token_count == inputs["vision_features"].shape[0]
        assert inputs["spatial_memory_position"].shape == (frame_count, token_count, batch_size, channels)
        assert inputs["object_pointers"].shape[1:] == (batch_size, channels)
    frame_counts: set[int] = {inputs["spatial_memory"].shape[0] for inputs, _ in recordings["memory_attention"].calls}
    assert len(frame_counts) > 1


def test_parts_require_every_image_feature(tracker_checkpoints: dict[ObjectTrackerBackend, Path]) -> None:
    model, _ = MemoryObjectTracker.load_model(
        ObjectTrackerBackend.SAM2, checkpoint_of(tracker_checkpoints[ObjectTrackerBackend.SAM2])
    )
    parts: MemoryTrackerParts[ModelRuntime] = MemoryTrackerParts.modules_of(model).to_runtime(
        TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
    )
    decoder: ModelRuntime = parts.single_mask_decoder
    with pytest.raises(ValueError, match="every image feature"):
        MemoryTrackerParts(
            vision=decoder,
            single_mask_decoder=decoder,
            multi_mask_decoder=decoder,
            memory_attention=parts.memory_attention,
            memory_encoder=parts.memory_encoder,
        )
