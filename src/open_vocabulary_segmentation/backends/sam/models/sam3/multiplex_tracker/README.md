# multiplex_tracker

## Overview

Video object tracking with SAM 3.1 (`facebook/sam3.1`), which follows up to 16 objects given by masks in one pass.
`ObjectTrackerLoader` opens it for the `sam3` backend when the checkpoint is one of SAM 3.1.

The model and its memory are the package [sam31-tracker](https://github.com/ry-yoshida-dev/sam31-tracker), which the
`sam31-tracking` extra installs. It is a derivative work of Meta's code **under the SAM License**, not the MIT License of
this package; its README tells how objects share the passes and where it differs from Meta's predictor. This folder loads
its weights, feeds it frames and prompts, and turns its masks into `TrackedFrame`s.

## Components

| Component | Description |
| --------- | ----------- |
| [object_tracker.py](./object_tracker.py) | `MultiplexObjectTracker`: loads the model and opens sessions. |
| [tracking_session.py](./tracking_session.py) | `MultiplexTrackingSession`: propagation and streaming over the frames of a video. |
| [prompt_converter.py](./prompt_converter.py) | `PromptConverter`: prompts of this package as those of `sam31_tracker`. |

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
