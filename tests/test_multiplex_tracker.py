"""Object tracking of SAM 3.1 on a tiny random checkpoint."""

import dataclasses
import shutil
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
import torch
from image_container import BinaryImage
from inference_engine import Device, Precision, RuntimeSettings
from model_downloader import WeightsSettings
from multiplex_checkpoint_writer import WEIGHTS_FILE
from sam31_tracker import BucketPool, MultiplexTrackerModel
from sam31_tracker.buckets import MemoryBank
from tracking_scenarios import (
    BOX_PROMPT,
    FRAME_COUNT,
    MASK_PROMPT,
    assert_same_frames,
    box_mask,
    noise_frames,
    track_offline,
    track_stream,
)

from open_vocabulary_segmentation import (
    ObjectPrompt,
    ObjectTrackerBackend,
    ObjectTrackerLoader,
    ObjectTrackerSettings,
    ObjectTrackingParameters,
    ObjectTrackingSession,
    PropagationDirection,
    TrackedFrame,
)
from open_vocabulary_segmentation.backends.sam.models.sam3.multiplex_tracker import (
    MultiplexObjectTracker,
    MultiplexTrackingSession,
)
from open_vocabulary_segmentation.loading.checkpoint import Checkpoint
from open_vocabulary_segmentation.video.object_tracking import loader

TOLERANCE: float = 1e-4
LEFT_MASK: ObjectPrompt = ObjectPrompt(mask=box_mask(2, 4, 20, 40))
MIDDLE_MASK: ObjectPrompt = ObjectPrompt(mask=box_mask(22, 8, 40, 44))
RIGHT_MASK: ObjectPrompt = ObjectPrompt(mask=box_mask(42, 2, 62, 30))


@pytest.fixture(scope="module")
def tracker(sam31_checkpoint: Path) -> MultiplexObjectTracker:
    loaded = ObjectTrackerLoader.load(settings_of(sam31_checkpoint))
    assert isinstance(loaded, MultiplexObjectTracker)
    return loaded


def settings_of(
    checkpoint: Path, parameters: ObjectTrackingParameters | None = None, conditioning_frame_limit: int = 8
) -> ObjectTrackerSettings:
    return ObjectTrackerSettings(
        backend=ObjectTrackerBackend.SAM3,
        weights=WeightsSettings(name=str(checkpoint), is_pickle_allowed=True),
        parameters=parameters or ObjectTrackingParameters(),
        stream_conditioning_frame_limit=conditioning_frame_limit,
        execution=RuntimeSettings(device=Device.CPU),
    )


def pool_of(session: ObjectTrackingSession) -> BucketPool:
    assert isinstance(session, MultiplexTrackingSession)
    return session.pool


def groups_of(session: ObjectTrackingSession) -> list[tuple[int, ...]]:
    return [bucket.object_ids for bucket in pool_of(session).buckets]


def test_the_tracker_has_every_weight_of_the_checkpoint(
    tracker: MultiplexObjectTracker, sam31_tracker_reference: MultiplexTrackerModel
) -> None:
    loaded: dict[str, torch.Tensor] = tracker.model.state_dict()
    expected: dict[str, torch.Tensor] = sam31_tracker_reference.state_dict()
    assert set(loaded) == set(expected)
    for name, weight in expected.items():
        if not name.startswith("prompting.promptable."):
            assert torch.equal(loaded[name], weight), name


def test_an_unknown_tensor_is_refused(sam31_checkpoint: Path, tmp_path: Path) -> None:
    directory: Path = tmp_path / "edited"
    shutil.copytree(sam31_checkpoint, directory)
    tensors: dict[str, torch.Tensor] = torch.load(directory / WEIGHTS_FILE, weights_only=True)
    torch.save(tensors | {"tracker.model.new_head": torch.ones(1)}, directory / WEIGHTS_FILE)
    with pytest.raises(ValueError, match=r"tracker\.model\.new_head"):
        ObjectTrackerLoader.load(settings_of(directory))


def test_the_missing_extra_is_named_before_the_weights_are_read(
    sam31_checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loader, "find_spec", find_nothing)
    monkeypatch.setattr(Checkpoint, "load_pickled_tensors", None)
    with pytest.raises(ModuleNotFoundError, match=r"SAM License.*\[sam31-tracking\]"):
        ObjectTrackerLoader.load(settings_of(sam31_checkpoint))


def find_nothing(name: str) -> None:
    return None


def forget_nothing(bank: MemoryBank, frame_index: int, prompted_frame_limit: int) -> None:
    return None


@pytest.mark.parametrize("prompt", [BOX_PROMPT, MASK_PROMPT])
def test_offline_session_tracks_corrects_and_goes_backwards(
    tracker: MultiplexObjectTracker, prompt: ObjectPrompt
) -> None:
    tracked: list[TrackedFrame] = track_offline(tracker.start_session(noise_frames(FRAME_COUNT)), prompt)
    assert [frame.frame_index for frame in tracked] == [0, *range(FRAME_COUNT), 3, *range(FRAME_COUNT)]
    assert [frame.object_ids.tolist() for frame in tracked] == [[1, 2]] * (1 + FRAME_COUNT) + [[1, 2, 3]] * 7


@pytest.mark.parametrize("prompts", [{1: BOX_PROMPT}, {4: LEFT_MASK, 2: RIGHT_MASK}])
def test_stream_agrees_with_the_whole_video(
    tracker: MultiplexObjectTracker, prompts: Mapping[int, ObjectPrompt]
) -> None:
    frames = noise_frames(FRAME_COUNT)
    session: ObjectTrackingSession = tracker.start_session(frames)
    session.prompt_objects(1, prompts)
    offline: list[TrackedFrame] = list(session.propagate(max_frame_count=1))
    # An object prompted earlier would also be tracked on the frames before its prompt.
    session.prompt_objects(3, {5: MIDDLE_MASK})
    offline += session.propagate(start_frame_index=3)
    stream: ObjectTrackingSession = tracker.start_stream()
    online: list[TrackedFrame] = [
        stream.track_next(frame, prompts if index == 1 else {5: MIDDLE_MASK} if index == 3 else None)
        for index, frame in enumerate(frames)
    ]
    assert len(online[0]) == 0
    for streamed, whole in zip(online[1:], offline, strict=True):
        assert streamed.frame_index == whole.frame_index
        assert np.array_equal(streamed.object_ids, whole.object_ids)
        for tracked_object in streamed:
            assert np.array_equal(tracked_object.mask, whole.object(tracked_object.object_id).mask)


def test_pruning_changes_no_mask(sam31_checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Every prompted frame is attended to, so only frames out of reach may be forgotten.
    pruning = ObjectTrackerLoader.load(
        settings_of(sam31_checkpoint, ObjectTrackingParameters(attended_conditioning_frame_count=0))
    )
    frames = [*noise_frames(FRAME_COUNT), *noise_frames(FRAME_COUNT)]
    stream: ObjectTrackingSession = pruning.start_stream()
    pruned: list[TrackedFrame] = track_stream(stream, frames)
    for bucket in pool_of(stream).buckets:
        # The tiny model attends to the object pointers of 3 past frames.
        assert set(bucket.memory.tracked_frames) == {9, 10, 11}
    monkeypatch.setattr(MemoryBank, "prune", forget_nothing)
    stream = pruning.start_stream()
    assert_same_frames(track_stream(stream, frames), pruned)
    assert len(pool_of(stream).buckets[0].memory.tracked_frames) == len(frames) - 1


def test_a_stream_keeps_the_first_and_the_latest_prompted_frames(sam31_checkpoint: Path) -> None:
    stream: ObjectTrackingSession = ObjectTrackerLoader.load(
        settings_of(sam31_checkpoint, conditioning_frame_limit=3)
    ).start_stream()
    for frame in noise_frames(FRAME_COUNT):
        stream.track_next(frame, {1: BOX_PROMPT})
    assert set(pool_of(stream).buckets[0].memory.prompted_frames) == {0, 4, 5}


def test_masks_share_a_bucket_however_they_are_given(tracker: MultiplexObjectTracker) -> None:
    frames = noise_frames(FRAME_COUNT)
    together: ObjectTrackingSession = tracker.start_session(frames)
    together.prompt_objects(0, {1: LEFT_MASK, 2: MIDDLE_MASK, 3: RIGHT_MASK})
    apart: ObjectTrackingSession = tracker.start_session(frames)
    apart.prompt_object(0, 1, LEFT_MASK)
    apart.prompt_objects(0, {2: BOX_PROMPT, 3: LEFT_MASK})
    # The last prompt of an object on a frame counts.
    apart.prompt_objects(0, {2: MIDDLE_MASK, 3: RIGHT_MASK})
    assert groups_of(together) == [(1, 2, 3)]
    assert sorted(sum(groups_of(apart), ())) == [1, 2, 3]
    again: ObjectTrackingSession = tracker.start_session(frames)
    for object_id, prompt in ((1, LEFT_MASK), (2, MIDDLE_MASK), (3, RIGHT_MASK)):
        again.prompt_object(0, object_id, prompt)
    assert groups_of(again) == [(1, 2, 3)]
    assert_same_frames(list(again.propagate()), list(together.propagate()))


def test_a_corrected_object_leaves_its_shared_bucket(tracker: MultiplexObjectTracker) -> None:
    frames = noise_frames(FRAME_COUNT)
    session: ObjectTrackingSession = tracker.start_session(frames)
    session.prompt_objects(0, {1: LEFT_MASK, 2: RIGHT_MASK})
    list(session.propagate())
    session.prompt_object(3, 2, BOX_PROMPT)
    assert groups_of(session) == [(1,), (2,)]
    assert [frame.object_ids.tolist() for frame in session.propagate()] == [[1, 2]] * FRAME_COUNT


def test_an_empty_mask_is_an_absent_object(tracker: MultiplexObjectTracker) -> None:
    session: ObjectTrackingSession = tracker.start_session(noise_frames(2))
    frame: TrackedFrame = session.prompt_object(0, 1, ObjectPrompt(mask=box_mask(0, 0, 0, 0)))
    assert not frame.object(1).mask.any()
    assert frame.presence_scores[0] < TOLERANCE


def test_a_given_mask_is_shown_as_given(tracker: MultiplexObjectTracker) -> None:
    # The logits are 16 pixels wide, so the borders move.
    frame: TrackedFrame = tracker.start_session(noise_frames(2)).prompt_object(0, 1, LEFT_MASK)
    assert isinstance(LEFT_MASK.mask, BinaryImage)
    assert (frame.object(1).mask == LEFT_MASK.mask.value).mean() > 0.9


def test_reset_forgets_the_objects(tracker: MultiplexObjectTracker) -> None:
    session: ObjectTrackingSession = tracker.start_session(noise_frames(2))
    session.prompt_object(0, 1, BOX_PROMPT)
    session.reset()
    session.prompt_object(1, 2, BOX_PROMPT)
    assert groups_of(session) == [(2,)]


def test_a_backward_pass_from_the_first_frame_tracks_it_alone(tracker: MultiplexObjectTracker) -> None:
    session: ObjectTrackingSession = tracker.start_session(noise_frames(3))
    session.prompt_object(2, 1, BOX_PROMPT)
    assert [frame.frame_index for frame in session.propagate(PropagationDirection.BACKWARD)] == [2, 1, 0]
    backward: list[TrackedFrame] = list(session.propagate(PropagationDirection.BACKWARD, start_frame_index=0))
    assert [frame.frame_index for frame in backward] == [0]


@pytest.mark.parametrize(
    "parameters",
    [
        ObjectTrackingParameters(is_multimask_enabled=False),
        ObjectTrackingParameters(is_multimask_used_on_tracking=False),
        ObjectTrackingParameters(multimask_minimum_point_count=1),
    ],
)
def test_tracking_with_a_single_mask_is_refused(sam31_checkpoint: Path, parameters: ObjectTrackingParameters) -> None:
    with pytest.raises(ValueError, match="three candidate masks only"):
        ObjectTrackerLoader.load(settings_of(sam31_checkpoint, parameters))


def test_frames_and_memory_can_stay_on_the_device(sam31_checkpoint: Path, tracker: MultiplexObjectTracker) -> None:
    on_device = ObjectTrackerLoader.load(
        dataclasses.replace(
            settings_of(sam31_checkpoint), is_frame_storage_on_device=True, is_tracking_state_on_device=True
        )
    )
    frames = noise_frames(3)
    first, second = on_device.start_session(frames), tracker.start_session(frames)
    for session in (first, second):
        session.prompt_object(0, 1, BOX_PROMPT)
    assert_same_frames(list(first.propagate()), list(second.propagate()))


def test_half_precision_tracks_and_corrects(sam31_checkpoint: Path) -> None:
    half = ObjectTrackerLoader.load(
        dataclasses.replace(
            settings_of(sam31_checkpoint), execution=RuntimeSettings(device=Device.CPU, precision=Precision.BFLOAT16)
        )
    )
    session: ObjectTrackingSession = half.start_session(noise_frames(FRAME_COUNT))
    session.prompt_objects(0, {1: LEFT_MASK, 2: RIGHT_MASK, 3: BOX_PROMPT})
    list(session.propagate())
    session.prompt_object(3, 2, BOX_PROMPT)
    tracked: list[TrackedFrame] = list(session.propagate())
    assert [frame.object_ids.tolist() for frame in tracked] == [[1, 2, 3]] * FRAME_COUNT
    assert all(np.isfinite(frame.presence_scores).all() for frame in tracked)
