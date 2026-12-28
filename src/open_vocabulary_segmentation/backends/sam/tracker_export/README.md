# tracker_export

## Overview

What the exporters of the object trackers ([memory_tracker/export/](../memory_tracker/export/README.md)) and of the
SAM 3 concept tracker ([sam3/concept_tracker_export/](../models/sam3/concept_tracker_export/README.md)) share. The parts of a
tracker take memories and pointers that only a tracking run produces, so an exporter lets the model track noise frames,
records what each part receives and traces the part on it. In a Triton repository, these parts get `max_batch_size`
0, since their first axis is not a batch of requests.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx_source.py](./onnx_source.py) | `TrackerOnnxSource`, base of what the tracker exporters give InferenceEngine: the parts, and the processor and rest of the model saved with them. |
| [recorded_parts.py](./recorded_parts.py) | `RecordedParts`, which records the parts of a video model during the example run and gives them with example inputs. |
| [call_recorder.py](./call_recorder.py) | `CallRecorder`, which runs a part, records its inputs and gives the largest call, repeated along the dynamic axes, to trace it on. |
| [noise_frame_generator.py](./noise_frame_generator.py) | `NoiseFrameGenerator`, the reproducible noise frames of the example run. |
