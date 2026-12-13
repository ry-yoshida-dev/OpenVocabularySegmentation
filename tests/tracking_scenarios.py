"""Tracking scenarios shared by the tests of video trackers on graphs."""

from pathlib import Path

import numpy as np
from image_container import BinaryImage
from inference_engine import Device
from PIL import Image

from open_vocabulary_segmentation import (
    ObjectPrompt,
    ObjectTrackerSettings,
    PropagationDirection,
    TrackedFrame,
    TrackerBackend,
    TrackingSession,
)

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


BOX_PROMPT: ObjectPrompt = ObjectPrompt.from_coordinates(box_xyxy=(4.0, 24.0, 28.0, 46.0))
MASK_PROMPT: ObjectPrompt = ObjectPrompt(mask=box_mask(4, 24, 28, 46))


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


def assert_same_frames(actual: list[TrackedFrame], expected: list[TrackedFrame], tolerance: float = 1e-6) -> None:
    assert len(actual) == len(expected)
    for actual_frame, expected_frame in zip(actual, expected, strict=True):
        assert actual_frame.frame_index == expected_frame.frame_index
        np.testing.assert_array_equal(actual_frame.object_ids, expected_frame.object_ids)
        np.testing.assert_array_equal(actual_frame.masks, expected_frame.masks)
        np.testing.assert_allclose(actual_frame.presence_scores, expected_frame.presence_scores, atol=tolerance)
