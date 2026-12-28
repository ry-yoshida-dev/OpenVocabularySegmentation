from dataclasses import fields
from pathlib import Path

from image_tools import ImageSize
from inference_engine import Device, ModelRuntime, Precision, TorchDevicePlacement
from local_checkpoint import checkpoint_of
from open_vocabulary_detector import Prompt
from PIL import Image
from recording_runtime import RecordingRuntime
from tracking_scenarios import FRAME_COUNT, assert_same_concept_frames, concept_settings_of, noise_frames

from open_vocabulary_segmentation import (
    ConceptFrame,
    ConceptTrackerLoader,
    ConceptTrackerSettings,
    ConceptTrackingSession,
)
from open_vocabulary_segmentation.backends.sam.memory_tracker.parts import MemoryTrackerParts
from open_vocabulary_segmentation.backends.sam.models.sam3 import (
    PromptEncoder,
    Sam3ConceptTracker,
    Sam3ConceptTrackingSession,
)
from open_vocabulary_segmentation.backends.sam.models.sam3.parts import (
    Sam3ConceptParts,
    Sam3VideoParts,
)
from open_vocabulary_segmentation.loading.checkpoint import Checkpoint

PROMPT: Prompt = Prompt.from_class_names(("car",))


def plain_session(checkpoint: Path, frames: list[Image.Image] | None) -> ConceptTrackingSession:
    """Session of the ``transformers`` video model itself; only the prompt encoder runs the detector as parts."""
    device_placement: TorchDevicePlacement = TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
    settings: ConceptTrackerSettings = concept_settings_of(checkpoint)
    model, processor = Sam3ConceptTracker.load_model(checkpoint_of(checkpoint))
    device_placement.prepare_model(model)
    concept: Sam3ConceptParts[ModelRuntime] = Sam3ConceptParts.modules_of(Sam3VideoParts.detector_of(model)).to_runtime(
        device_placement
    )
    return Sam3ConceptTrackingSession(
        model=model,
        processor=processor,
        inference_session=processor.init_video_session(
            video=frames, inference_device=device_placement.device, dtype=device_placement.dtype
        )
        if frames is not None
        else processor.init_video_session(inference_device=device_placement.device, dtype=device_placement.dtype),
        device_placement=device_placement,
        prompt_encoding=PromptEncoder(concept, processor).encode(PROMPT),
        settings=settings,
        image_size=None if frames is None else ImageSize.from_image(frames[0]),
        frame_count=0 if frames is None else len(frames),
    )


def recorded_tracker(checkpoint: Path) -> tuple[Sam3ConceptTracker, dict[str, RecordingRuntime]]:
    device_placement: TorchDevicePlacement = TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
    located: Checkpoint = checkpoint_of(checkpoint)
    model, processor = Sam3ConceptTracker.load_model(located)
    device_placement.prepare_model(model)
    parts: Sam3VideoParts[ModelRuntime] = Sam3VideoParts.modules_of(model).to_runtime(device_placement)
    recordings: dict[str, RecordingRuntime] = {
        field.name: RecordingRuntime(getattr(parts.tracker, field.name))
        for field in fields(MemoryTrackerParts)
        if field.name != "vision"
    }
    concept_recordings: dict[str, RecordingRuntime] = {
        field.name: RecordingRuntime(getattr(parts.concept, field.name)) for field in fields(Sam3ConceptParts)
    }
    recorded: Sam3VideoParts[ModelRuntime] = Sam3VideoParts(
        concept=Sam3ConceptParts(**concept_recordings),
        tracker=MemoryTrackerParts(vision=None, **recordings),
    )
    recorded.install(model)
    return Sam3ConceptTracker(
        settings=concept_settings_of(checkpoint),
        license=located.license,
        model=model,
        processor=processor,
        device_placement=device_placement,
        prompt_encoder=PromptEncoder(recorded.concept, processor),
    ), recordings | concept_recordings


def test_offline_concept_tracking_on_parts_matches_the_transformers_model(sam3_video_checkpoint: Path) -> None:
    frames: list[Image.Image] = noise_frames(FRAME_COUNT)
    tracker, recordings = recorded_tracker(sam3_video_checkpoint)
    actual: list[ConceptFrame] = list(tracker.start_session(frames, PROMPT).propagate())
    expected: list[ConceptFrame] = list(plain_session(sam3_video_checkpoint, frames).propagate())
    assert_same_concept_frames(actual, expected)
    assert any(len(frame) > 0 for frame in actual)
    called: set[str] = {name for name, recording in recordings.items() if recording.calls}
    # SAM 3 video tracks with multimask outputs, and a text prompt needs no geometry.
    assert called == {"vision", "text", "detector", "multi_mask_decoder", "memory_attention", "memory_encoder"}


def test_concept_streaming_on_parts_matches_the_transformers_model(sam3_video_checkpoint: Path) -> None:
    frames: list[Image.Image] = noise_frames(FRAME_COUNT)
    stream: ConceptTrackingSession = ConceptTrackerLoader.load(concept_settings_of(sam3_video_checkpoint)).start_stream(
        PROMPT
    )
    reference: ConceptTrackingSession = plain_session(sam3_video_checkpoint, None)
    actual: list[ConceptFrame] = [stream.track_next(frame) for frame in frames]
    expected: list[ConceptFrame] = [reference.track_next(frame) for frame in frames]
    assert_same_concept_frames(actual, expected)
