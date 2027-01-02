from collections.abc import Callable
from dataclasses import fields, replace
from functools import partial
from pathlib import Path
from typing import cast

import pytest
import torch
from image_tools import ImageSize
from inference_engine import Device, ModelRuntime, Precision, TorchDevicePlacement
from local_checkpoint import checkpoint_of
from open_vocabulary_detector import Prompt
from PIL import Image
from recording_runtime import RecordingRuntime
from tracking_scenarios import FRAME_COUNT, assert_same_concept_frames, concept_settings_of, noise_frames
from transformers import Sam3Model, Sam3VideoProcessor

from open_vocabulary_segmentation import (
    ConceptFrame,
    ConceptTracker,
    ConceptTrackerLoader,
    ConceptTrackerSettings,
    ConceptTrackingParameters,
    ConceptTrackingSession,
    PropagationDirection,
)
from open_vocabulary_segmentation.backends.sam.memory_tracker.parts import MemoryTrackerParts
from open_vocabulary_segmentation.backends.sam.models.sam3 import (
    PromptEncoder,
    Sam3ConceptTracker,
    Sam3ConceptTrackingSession,
)
from open_vocabulary_segmentation.backends.sam.models.sam3.parts import (
    Sam3ConceptParts,
    Sam3GeometryModule,
    Sam3VideoParts,
)
from open_vocabulary_segmentation.loading.checkpoint import Checkpoint

PROMPT: Prompt = Prompt.from_class_names(("car",))


def plain_session(checkpoint: Path, frames: list[Image.Image] | None) -> ConceptTrackingSession:
    """
    Session of the ``transformers`` video model itself; only the prompt encoder runs the detector as parts.

    The detector is given an ignored box, without which it leaves the CLS token of the frame out of the prompt.
    """
    device_placement: TorchDevicePlacement = TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
    settings: ConceptTrackerSettings = concept_settings_of(checkpoint)
    model, processor = Sam3ConceptTracker.load_model(checkpoint_of(checkpoint))
    device_placement.prepare_model(model)
    detector: Sam3Model = Sam3VideoParts.detector_of(model)
    concept: Sam3ConceptParts[ModelRuntime] = Sam3ConceptParts.modules_of(detector).to_runtime(device_placement)
    forward: partial[object] = partial(
        detector.forward,
        input_boxes=torch.zeros(1, 1, 4),
        input_boxes_labels=cast(torch.LongTensor, torch.full((1, 1), Sam3GeometryModule.PADDING_LABEL)),
    )
    vars(detector)["forward"] = forward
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


@pytest.mark.parametrize("height", [1, 3])
def test_concepts_are_tracked_in_frames_as_high_as_an_image_has_channels(
    sam3_video_checkpoint: Path, height: int
) -> None:
    frames: list[Image.Image] = [frame.resize((60, height)) for frame in noise_frames(2)]
    session: ConceptTrackingSession = ConceptTrackerLoader.load(
        concept_settings_of(sam3_video_checkpoint)
    ).start_session(frames, PROMPT)
    assert [frame.instances.masks.shape[1:] for frame in session.propagate()] == [(height, 60)] * 2


def test_a_repeated_propagation_gives_the_same_tracks(sam3_video_checkpoint: Path) -> None:
    session: ConceptTrackingSession = ConceptTrackerLoader.load(
        concept_settings_of(sam3_video_checkpoint)
    ).start_session(noise_frames(FRAME_COUNT), PROMPT)
    first: list[ConceptFrame] = list(session.propagate())
    assert any(len(frame) for frame in first)
    assert_same_concept_frames(list(session.propagate()), first)


@pytest.mark.parametrize(
    ("direction", "max_frame_count", "frame_indices"),
    [
        (PropagationDirection.BACKWARD, None, [3, 2, 1, 0]),
        (PropagationDirection.BACKWARD, 1, [3, 2]),
        (PropagationDirection.BIDIRECTIONAL, None, [3, 4, 5, 2, 1, 0]),
        (PropagationDirection.BIDIRECTIONAL, 1, [3, 4, 2]),
    ],
)
def test_every_pass_starts_on_the_start_frame(
    sam3_video_checkpoint: Path, direction: PropagationDirection, max_frame_count: int | None, frame_indices: list[int]
) -> None:
    session: ConceptTrackingSession = ConceptTrackerLoader.load(
        concept_settings_of(sam3_video_checkpoint)
    ).start_session(noise_frames(FRAME_COUNT), PROMPT)
    tracked: list[ConceptFrame] = list(session.propagate(direction, 3, max_frame_count))
    assert [frame.frame_index for frame in tracked] == frame_indices


def test_instances_below_the_confidence_threshold_are_hidden(sam3_video_checkpoint: Path) -> None:
    settings: ConceptTrackerSettings = concept_settings_of(sam3_video_checkpoint)
    frames: list[Image.Image] = noise_frames(3)
    everything: list[ConceptFrame] = list(ConceptTrackerLoader.load(settings).start_session(frames, PROMPT).propagate())
    confidences: list[float] = [value for frame in everything for value in frame.instances.confidences.tolist()]
    threshold: float = max(confidences)
    assert min(confidences) < threshold
    tracker: ConceptTracker = ConceptTrackerLoader.load(replace(settings, confidence_threshold=threshold))
    confident: list[ConceptFrame] = list(tracker.start_session(frames, PROMPT).propagate())
    assert [frame.track_ids.tolist() for frame in confident] == [
        frame.track_ids[frame.instances.confidences >= threshold].tolist() for frame in everything
    ]


def test_a_stream_drops_tracks_without_a_visible_instance(
    sam3_video_checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream: ConceptTrackingSession = ConceptTrackerLoader.load(
        replace(concept_settings_of(sam3_video_checkpoint), stream_lost_track_frame_count=2)
    ).start_stream(PROMPT)
    frames: list[Image.Image] = noise_frames(3)
    stream.track_next(frames[0])
    first_tracks: set[int] = set(stream.track_ids)
    assert first_tracks
    postprocess: Callable[..., dict[str, object]] = cast(
        Callable[..., dict[str, object]], Sam3VideoProcessor.postprocess_outputs
    )

    def without_masks(*arguments: object, **options: object) -> dict[str, object]:
        processed: dict[str, object] = postprocess(*arguments, **options)
        masks: object = processed["masks"]
        assert isinstance(masks, torch.Tensor)
        return processed | {"masks": torch.zeros_like(masks)}

    monkeypatch.setattr(Sam3VideoProcessor, "postprocess_outputs", without_masks)
    stream.track_next(frames[1])
    assert first_tracks <= set(stream.track_ids)
    stream.track_next(frames[2])
    assert first_tracks.isdisjoint(stream.track_ids)


def test_every_parameter_overrides_its_value_of_the_model(sam3_video_checkpoint: Path) -> None:
    model, _ = Sam3ConceptTracker.load_model(checkpoint_of(sam3_video_checkpoint))
    parameters: ConceptTrackingParameters = ConceptTrackingParameters(
        detection_threshold=0.11,
        new_track_threshold=0.12,
        detection_nms_iou_threshold=0.13,
        association_iou_threshold=0.14,
        track_association_iou_threshold=0.15,
        hotstart_delay=23,
        hotstart_unmatched_frame_count=21,
        hotstart_duplicate_frame_count=22,
        recondition_interval=24,
        recondition_confidence_threshold=0.16,
        recondition_iou_threshold=0.17,
        occlusion_suppression_iou_threshold=0.18,
        max_object_count=25,
        fill_hole_area=26,
    )
    Sam3ConceptTracker.apply_parameters(model, parameters)
    assert (model.score_threshold_detection, model.new_det_thresh, model.det_nms_thresh) == (0.11, 0.12, 0.13)
    assert (model.assoc_iou_thresh, model.trk_assoc_iou_thresh) == (0.14, 0.15)
    assert (model.hotstart_delay, model.hotstart_unmatch_thresh, model.hotstart_dup_thresh) == (23, 21, 22)
    assert (model.recondition_every_nth_frame, model.high_conf_thresh, model.high_iou_thresh) == (24, 0.16, 0.17)
    assert model.suppress_overlapping_based_on_recent_occlusion_threshold == 0.18
    assert (model.max_num_objects, model.fill_hole_area) == (25, 26)
