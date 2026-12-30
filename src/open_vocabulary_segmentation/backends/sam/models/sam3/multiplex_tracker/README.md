# multiplex_tracker

> **This folder is not under the MIT License of the package.** Its code is a derivative work of
> [SAM 3](https://github.com/facebookresearch/sam3) by Meta, with changes, and is distributed under the
> [SAM License](./LICENSE), which also restricts what it may be used for. [NOTICE](./NOTICE) names the files it was
> written from and what was changed.

## Overview

Video object tracking with SAM 3.1 (`facebook/sam3.1`), which follows up to 16 objects in one pass: the objects of a
**bucket** share one memory, in which each has a slot. `ObjectTrackerLoader` opens it for the `sam3` backend when the
checkpoint is one of SAM 3.1; it runs with PyTorch only.

- **Prompts** are segmented on their frame alone, one object at a time, without looking at the memory. A mask is taken as
  it is, a mask segmented from points or a box is the best of three candidates if there is one point at most.
- **Buckets**: an object marked by points or a box has a bucket of its own, so tracking `n` of them takes `n` passes.
  Objects given by masks on one frame share buckets, except those whose masks overlap.
- **Corrections**: an object corrected on another frame leaves a shared bucket for one of its own, unless every object of
  the bucket gets a new mask there.
- **Memory**: a frame attends to the masks of the 6 frames before it and of the prompted frames closest in time (4 unless
  `attended_conditioning_frame_count` says otherwise), and to the object pointers of 15 frames before it. A stream forgets
  the rest.

An offline session keeps about 5 MB of image features per frame, 3 MB per frame and bucket, and 0.3 MB per frame and
object.

It differs from Meta's predictor on purpose:

- Meta puts new objects into buckets with free slots whatever their masks; here overlapping masks are kept apart, since a
  pixel belongs to one object of a bucket and one mask would erase the other.
- When an object is corrected, Meta forgets the masks of its tracked and prompted frames; here those of the prompted frames
  are encoded again for the object alone.
- A second correction on the same frame starts from the new prompt alone, not from the mask of the first one.

## Components

| Component | Description |
| --------- | ----------- |
| [LICENSE](./LICENSE), [NOTICE](./NOTICE) | SAM License, and the origin of the code. |
| [network/](./network/README.md) | The model: segmentation of prompts, memory attention, mask decoder and memory encoder. |
| [object_tracker.py](./object_tracker.py) | `MultiplexObjectTracker`: loads the model and opens sessions. |
| [tracking_session.py](./tracking_session.py) | `MultiplexTrackingSession`: propagation and streaming over the frames of a video. |
| [bucket_pool.py](./bucket_pool.py) | `BucketPool`: distributes the objects over buckets, and prompts, tracks and removes them. |
| [bucket.py](./bucket.py) | `Bucket`: tracks up to 16 objects with one memory. |
| [slot_assignment.py](./slot_assignment.py), [slot_count.py](./slot_count.py) | `SlotAssignment`: which object each slot of a bucket holds; the number of slots. |
| [memory_bank.py](./memory_bank.py) | `MemoryBank`: the frames a bucket remembers, and which of them a frame attends to. |
| [memory_limits.py](./memory_limits.py) | `MemoryLimits`: how much of the past a frame attends to. |
| [remembered_frame.py](./remembered_frame.py) | `RememberedFrame`: what a bucket keeps of one frame. |
| [bucket_masks.py](./bucket_masks.py) | `BucketMasks`: masks of the objects of a bucket on one frame. |
| [frame_encoding.py](./frame_encoding.py) | `FrameEncoding`: image features of one frame, for prompts and for tracking. |
| [prompt_masks.py](./prompt_masks.py) | `PromptMasks`: masks of prompted objects as the memory takes them. |
| [given_mask.py](./given_mask.py) | `GivenMask`: a mask prompt, and whether it overlaps another. |

## Examples

```python
settings = ObjectTrackerSettings(
    backend=ObjectTrackerBackend.SAM3,
    weights=WeightsSettings(name="facebook/sam3.1", is_pickle_allowed=True),
)
session = ObjectTrackerLoader.load(settings).start_session(frames)
session.prompt_objects(0, {1: ObjectPrompt(mask=player), 2: ObjectPrompt(mask=ball)})
for frame in session.propagate():
    print(frame.frame_index, frame.object_ids)
```
