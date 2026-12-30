"""Object tracking of SAM 3.1 on a tiny random checkpoint."""

import dataclasses
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
import torch
from image_container import BinaryImage
from inference_engine import Device, Precision, RuntimeSettings
from model_downloader import WeightsSettings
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
from open_vocabulary_segmentation.backends.sam.models.sam3.multiplex_tracker.bucket import Bucket
from open_vocabulary_segmentation.backends.sam.models.sam3.multiplex_tracker.bucket_masks import BucketMasks
from open_vocabulary_segmentation.backends.sam.models.sam3.multiplex_tracker.bucket_pool import BucketPool
from open_vocabulary_segmentation.backends.sam.models.sam3.multiplex_tracker.memory_bank import MemoryBank
from open_vocabulary_segmentation.backends.sam.models.sam3.multiplex_tracker.memory_limits import MemoryLimits
from open_vocabulary_segmentation.backends.sam.models.sam3.multiplex_tracker.network import (
    MemoryWindow,
    MultiplexTrackerModel,
)
from open_vocabulary_segmentation.backends.sam.models.sam3.multiplex_tracker.network.rotary_attention import (
    RotaryAttention,
)
from open_vocabulary_segmentation.backends.sam.models.sam3.multiplex_tracker.remembered_frame import RememberedFrame
from open_vocabulary_segmentation.backends.sam.models.sam3.multiplex_tracker.slot_assignment import SlotAssignment
from open_vocabulary_segmentation.backends.sam.models.sam3.multiplex_tracker.slot_count import SLOT_COUNT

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


def assert_close_memory(first: Bucket, second: Bucket, frame_index: int) -> None:
    first_frame: RememberedFrame | None = first.memory.frame_at(frame_index)
    second_frame: RememberedFrame | None = second.memory.frame_at(frame_index)
    assert first_frame is not None and second_frame is not None
    assert first_frame.mask_memory is not None and second_frame.mask_memory is not None
    torch.testing.assert_close(first_frame.mask_memory, second_frame.mask_memory)
    torch.testing.assert_close(first_frame.pointers, second_frame.pointers)


def test_the_tracker_has_every_weight_of_the_checkpoint(
    tracker: MultiplexObjectTracker, sam31_tracker_reference: MultiplexTrackerModel
) -> None:
    loaded: dict[str, torch.Tensor] = tracker.model.state_dict()
    expected: dict[str, torch.Tensor] = sam31_tracker_reference.state_dict()
    assert set(loaded) == set(expected)
    for name, weight in expected.items():
        if not name.startswith("prompting.promptable."):
            assert torch.equal(loaded[name], weight), name


@pytest.mark.parametrize(
    ("removed", "added", "message"),
    [
        ("tracker.model.no_obj_embed_spatial", None, "absent_codes"),
        (None, "tracker.model.new_head", r"tracker\.model\.new_head"),
    ],
)
def test_other_tracker_tensors_are_refused(
    sam31_tracker_reference: MultiplexTrackerModel,
    sam31_checkpoint: Path,
    removed: str | None,
    added: str | None,
    message: str,
) -> None:
    tensors: dict[str, torch.Tensor] = torch.load(sam31_checkpoint / "sam3.1_multiplex.pt", weights_only=True)
    if removed is not None:
        del tensors[removed]
    if added is not None:
        tensors[added] = torch.ones(1)
    with pytest.raises(ValueError, match=message):
        sam31_tracker_reference.load_tracker_tensors(tensors)


def test_slots_agree_with_a_list_of_slots() -> None:
    generator: np.random.Generator = np.random.default_rng(0)
    for object_count in (1, 3, SLOT_COUNT):
        object_ids: list[int] = generator.permutation(100)[:object_count].tolist()
        slots: SlotAssignment = SlotAssignment(object_ids)
        expected: list[int | None] = [*object_ids, *[None] * (SLOT_COUNT - object_count)]
        for retired_id in [None, *generator.permutation(object_ids).tolist()[:-1]]:
            if retired_id is not None:
                slots.retire(retired_id)
                expected[expected.index(retired_id)] = None
            held: list[int] = [object_id for object_id in expected if object_id is not None]
            assert slots.object_ids == tuple(held)
            assert slots.is_used.tolist() == [object_id is not None for object_id in expected]
            values: torch.Tensor = torch.tensor(held, dtype=torch.float32)[:, None]
            by_slot: torch.Tensor = slots.to_slots(values)
            assert by_slot[:, 0].tolist() == [float(object_id or 0) for object_id in expected]
            assert torch.equal(slots.from_slots(by_slot), values)
            assert [slots.slot_of(object_id) for object_id in held] == [expected.index(value) for value in held]


@pytest.mark.parametrize("object_ids", [[], [1, 1], list(range(SLOT_COUNT + 1))])
def test_a_bucket_refuses_other_than_1_to_16_objects(object_ids: list[int]) -> None:
    with pytest.raises(ValueError, match="slot|holds"):
        SlotAssignment(object_ids)


def three_queries(attention: RotaryAttention, query: torch.Tensor, key: torch.Tensor) -> int:
    return 3


def forget_nothing(bank: MemoryBank, frame_index: int, prompted_frame_limit: int) -> None:
    return None


def remembered(frame_index: int) -> RememberedFrame:
    """Frame whose tensors all hold its index."""
    return RememberedFrame(
        masks=BucketMasks((1,), torch.zeros(1, 1, 1), torch.zeros(1)),
        pointers=torch.full((SLOT_COUNT, 1), float(frame_index)),
        image_embedding=torch.full((1, 1, 1, 1), float(frame_index)),
        mask_memory=torch.full((1, 1, 1, 1), float(frame_index)),
    )


def read_window(
    prompted: list[int], tracked: list[int], frame_index: int, is_reverse: bool, model: MultiplexTrackerModel
) -> tuple[dict[int, int], dict[int, int], int]:
    """Age code by frame of the mask memories, distance by frame of the pointers, and the distance limit."""
    bank: MemoryBank = MemoryBank(
        MemoryLimits(mask_memory_count=7, pointer_frame_count=16, attended_prompted_frame_count=4)
    )
    for index in prompted:
        bank.add_prompted(index, remembered(index))
    for index in tracked:
        bank.add_tracked(index, remembered(index))
    window: MemoryWindow = bank.window_of(frame_index, is_reverse, 30, model)
    codes: dict[int, int] = {
        int(memory.item()): code for memory, code in zip(window.mask_memories, window.age_codes, strict=True)
    }
    assert [int(features.item()) for features in window.image_features] == list(codes)
    distances: dict[int, int] = {
        int(pointers[0, 0]): distance
        for pointers, distance in zip(window.pointers, window.pointer_distances, strict=True)
    }
    assert len(distances) == len(window.pointers)
    return codes, distances, window.pointer_distance_limit


def test_a_frame_attends_to_the_prompted_frames_and_the_last_tracked_ones(
    sam31_tracker_reference: MultiplexTrackerModel,
) -> None:
    codes, distances, limit = read_window([0], list(range(1, 20)), 20, False, sam31_tracker_reference)
    # Frame 0 is older than the codes reach; the last tracked frame has the first code.
    assert codes == {0: 6, 19: 0, 18: 1, 17: 2, 16: 3, 15: 4, 14: 5}
    assert distances == {0: 20} | {20 - distance: distance for distance in range(1, 16)}
    assert limit == 15
    codes, distances, _ = read_window([12], [13, 11, 10], 9, True, sam31_tracker_reference)
    # Prompted frames are coded by their age from the other end.
    assert codes == {12: 3, 10: 0, 11: 1, 13: 3}
    assert distances == {12: 3, 10: 1, 11: 2, 13: 4}


def test_of_many_prompted_frames_the_closest_are_attended_to(sam31_tracker_reference: MultiplexTrackerModel) -> None:
    codes, distances, _ = read_window([0, 2, 4, 6, 8, 12], [7, 9], 10, False, sam31_tracker_reference)
    # 0 and 2 are not attended to as prompted frames; pointers reach them as past frames.
    assert codes == {8: 4, 12: 6, 6: 2, 4: 0, 9: 0, 7: 2}
    assert distances == {8: 2, 12: 2, 6: 4, 4: 6, 9: 1, 7: 3, 2: 8, 0: 10}


def test_blocks_of_queries_attend_as_all_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    generator: torch.Generator = torch.Generator().manual_seed(0)
    query, key = torch.randn(1, 16, 64, generator=generator), torch.randn(1, 37, 64, generator=generator)
    expected: torch.Tensor = RotaryAttention()(query, key, key, 5)
    monkeypatch.setattr(RotaryAttention, "_block_size", three_queries)
    torch.testing.assert_close(RotaryAttention()(query, key, key, 5), expected)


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


def test_marked_objects_and_overlapping_masks_have_buckets_of_their_own(tracker: MultiplexObjectTracker) -> None:
    session: ObjectTrackingSession = tracker.start_session(noise_frames(2))
    inside: ObjectPrompt = ObjectPrompt(mask=box_mask(6, 8, 16, 20))
    session.prompt_objects(0, {1: BOX_PROMPT, 2: LEFT_MASK, 3: inside, 4: RIGHT_MASK})
    assert groups_of(session) == [(1,), (2, 4), (3,)]


def test_seventeen_masks_take_two_buckets(tracker: MultiplexObjectTracker) -> None:
    session: ObjectTrackingSession = tracker.start_session(noise_frames(2))
    masks: dict[int, ObjectPrompt] = {
        index: ObjectPrompt(
            mask=box_mask(7 * (index % 9), 20 * (index // 9), 7 * (index % 9) + 6, 20 * (index // 9) + 18)
        )
        for index in range(SLOT_COUNT + 1)
    }
    session.prompt_objects(0, masks)
    assert groups_of(session) == [tuple(range(SLOT_COUNT)), (SLOT_COUNT,)]
    assert [len(frame) for frame in session.propagate()] == [SLOT_COUNT + 1] * 2


def test_a_corrected_object_leaves_its_shared_bucket(tracker: MultiplexObjectTracker) -> None:
    frames = noise_frames(FRAME_COUNT)
    session: ObjectTrackingSession = tracker.start_session(frames)
    session.prompt_objects(0, {1: LEFT_MASK, 2: RIGHT_MASK})
    list(session.propagate())
    session.prompt_object(3, 2, BOX_PROMPT)
    assert groups_of(session) == [(1,), (2,)]
    moved: Bucket = pool_of(session).buckets[1]
    # The prompted frame is encoded as if the object had been prompted alone.
    alone: ObjectTrackingSession = tracker.start_session(frames)
    alone.prompt_object(0, 2, RIGHT_MASK)
    assert_close_memory(moved, pool_of(alone).buckets[0], 0)
    assert all(frame.mask_memory is None for frame in moved.memory.tracked_frames.values())
    assert set(moved.memory.prompted_frames) == {0, 3}
    assert [frame.object_ids.tolist() for frame in session.propagate()] == [[1, 2]] * FRAME_COUNT


def test_objects_corrected_together_by_masks_keep_their_bucket(tracker: MultiplexObjectTracker) -> None:
    session: ObjectTrackingSession = tracker.start_session(noise_frames(FRAME_COUNT))
    session.prompt_objects(0, {1: LEFT_MASK, 2: RIGHT_MASK})
    list(session.propagate())
    session.prompt_objects(3, {2: LEFT_MASK, 1: RIGHT_MASK})
    assert groups_of(session) == [(1, 2)]
    assert set(pool_of(session).buckets[0].memory.prompted_frames) == {0, 3}
    session.prompt_objects(4, {2: LEFT_MASK, 1: LEFT_MASK})
    assert groups_of(session) == [(2,), (1,)]


def test_a_removed_object_leaves_an_empty_slot(tracker: MultiplexObjectTracker) -> None:
    session: ObjectTrackingSession = tracker.start_session(noise_frames(FRAME_COUNT))
    session.prompt_objects(0, {1: LEFT_MASK, 2: RIGHT_MASK, 3: BOX_PROMPT})
    pool: BucketPool = pool_of(session)
    pool.remove(3)
    pool.remove(1)
    assert groups_of(session) == [(2,)]
    assert pool.buckets[0].memory.prompted_frames[0].masks.object_ids == (1, 2)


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
