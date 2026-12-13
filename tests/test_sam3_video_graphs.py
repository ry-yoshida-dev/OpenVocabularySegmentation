from dataclasses import fields
from pathlib import Path

import numpy as np
from inference_engine import Device, Precision, TorchRuntime
from open_vocabulary_detector import ImageSize, Prompt
from PIL import Image
from recording_graph import RecordingGraph
from tracking_scenarios import FRAME_COUNT, noise_frames

from open_vocabulary_segmentation import ConceptFrame, ConceptTrackerSettings, ConceptTrackingSession
from open_vocabulary_segmentation.backends.memory_tracker.graphs import MemoryTrackerTowers
from open_vocabulary_segmentation.backends.sam3 import PromptEncoder, Sam3ConceptTracker, Sam3ConceptTrackingSession
from open_vocabulary_segmentation.backends.sam3.graphs import (
    Sam3ConceptModules,
    Sam3ConceptTowers,
    Sam3VideoModules,
    Sam3VideoTowers,
)

PROMPT: Prompt = Prompt.from_class_names(("car",))
TOLERANCE: float = 1e-6


def settings_of(checkpoint: Path) -> ConceptTrackerSettings:
    return ConceptTrackerSettings(weights_path=str(checkpoint), device=Device.CPU)


def plain_session(checkpoint: Path, frames: list[Image.Image] | None) -> ConceptTrackingSession:
    """Session of the ``transformers`` video model itself; only the prompt encoder runs the detector as graphs."""
    runtime: TorchRuntime = TorchRuntime(Device.CPU, Precision.FLOAT32)
    settings: ConceptTrackerSettings = settings_of(checkpoint)
    model, processor = Sam3ConceptTracker.load_model(settings)
    runtime.prepare_model(model)
    concept: Sam3ConceptTowers = Sam3ConceptModules.of(Sam3VideoTowers.detector_of(model)).to_towers(runtime)
    return Sam3ConceptTrackingSession(
        model=model,
        processor=processor,
        inference_session=processor.init_video_session(
            video=frames, inference_device=runtime.device, dtype=runtime.dtype
        )
        if frames is not None
        else processor.init_video_session(inference_device=runtime.device, dtype=runtime.dtype),
        runtime=runtime,
        prompt_encoding=PromptEncoder(concept, processor).encode(PROMPT),
        settings=settings,
        image_size=None if frames is None else ImageSize.from_image(frames[0]),
        frame_count=0 if frames is None else len(frames),
    )


def recorded_tracker(checkpoint: Path) -> tuple[Sam3ConceptTracker, dict[str, RecordingGraph]]:
    model, _ = Sam3ConceptTracker.load_model(settings_of(checkpoint))
    towers: Sam3VideoTowers = Sam3VideoModules.of(model).to_towers(TorchRuntime(Device.CPU, Precision.FLOAT32))
    recordings: dict[str, RecordingGraph] = {
        field.name: RecordingGraph(getattr(towers.tracker, field.name))
        for field in fields(MemoryTrackerTowers)
        if field.name != "vision"
    }
    concept_recordings: dict[str, RecordingGraph] = {
        field.name: RecordingGraph(getattr(towers.concept, field.name)) for field in fields(Sam3ConceptTowers)
    }
    recorded: Sam3VideoTowers = Sam3VideoTowers(
        concept=Sam3ConceptTowers(**concept_recordings),
        tracker=MemoryTrackerTowers(vision=None, **recordings),
    )
    return Sam3ConceptTracker(settings_of(checkpoint), recorded), recordings | concept_recordings


def assert_same_frames(actual: list[ConceptFrame], expected: list[ConceptFrame]) -> None:
    assert [frame.frame_index for frame in actual] == [frame.frame_index for frame in expected]
    for actual_frame, expected_frame in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(actual_frame.track_ids, expected_frame.track_ids)
        np.testing.assert_array_equal(actual_frame.instances.masks, expected_frame.instances.masks)
        np.testing.assert_array_equal(actual_frame.instances.query_ids, expected_frame.instances.query_ids)
        np.testing.assert_allclose(
            actual_frame.instances.confidences, expected_frame.instances.confidences, atol=TOLERANCE
        )
        np.testing.assert_allclose(actual_frame.tracker_scores, expected_frame.tracker_scores, atol=TOLERANCE)


def test_offline_concept_tracking_on_graphs_matches_the_transformers_model(sam3_video_checkpoint: Path) -> None:
    frames: list[Image.Image] = noise_frames(FRAME_COUNT)
    tracker, recordings = recorded_tracker(sam3_video_checkpoint)
    actual: list[ConceptFrame] = list(tracker.start_session(frames, PROMPT).propagate())
    expected: list[ConceptFrame] = list(plain_session(sam3_video_checkpoint, frames).propagate())
    assert_same_frames(actual, expected)
    assert any(len(frame) > 0 for frame in actual)
    called: set[str] = {name for name, recording in recordings.items() if recording.calls}
    # SAM 3 video tracks with multimask outputs, and a text prompt needs no geometry.
    assert called == {"vision", "text", "detector", "multi_mask_decoder", "memory_attention", "memory_encoder"}


def test_concept_streaming_on_graphs_matches_the_transformers_model(sam3_video_checkpoint: Path) -> None:
    frames: list[Image.Image] = noise_frames(FRAME_COUNT)
    stream: ConceptTrackingSession = Sam3ConceptTracker(settings_of(sam3_video_checkpoint)).start_stream(PROMPT)
    reference: ConceptTrackingSession = plain_session(sam3_video_checkpoint, None)
    actual: list[ConceptFrame] = [stream.track_next(frame) for frame in frames]
    expected: list[ConceptFrame] = [reference.track_next(frame) for frame in frames]
    assert_same_frames(actual, expected)
