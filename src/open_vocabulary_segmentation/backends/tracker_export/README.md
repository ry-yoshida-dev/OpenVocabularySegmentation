# tracker_export

## Overview

What the exporters of the object trackers ([memory_tracker/export/](../memory_tracker/export/README.md)) and of the
SAM 3 concept tracker ([sam3/concept_tracker_export/](../sam3/concept_tracker_export/README.md)) share. The graphs of a
tracker take memories and pointers that only a tracking run produces, so an exporter lets the model track noise frames,
records what each graph receives and traces the graph on it. In a Triton repository, these graphs get `max_batch_size`
0, since their first axis is not a batch of requests.

## Components

| Component | Description |
| --------- | ----------- |
| [recorded_graphs.py](./recorded_graphs.py) | `RecordedGraphs`, which records the graphs of a video model during the example run and describes them for an export. |
| [graph_call_recorder.py](./graph_call_recorder.py) | `GraphCallRecorder`, which runs a graph, records its inputs and gives the largest call, repeated along the dynamic axes, to trace it on. |
| [noise_frames.py](./noise_frames.py) | `NoiseFrames`, the reproducible noise frames of the example run. |
