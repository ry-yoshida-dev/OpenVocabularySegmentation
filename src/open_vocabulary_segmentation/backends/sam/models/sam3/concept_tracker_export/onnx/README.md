# onnx

## Overview

Writes the parts of SAM 3 video as ONNX models, for ONNX
Runtime or a Triton server. It is imported from this folder only, since an export needs the `onnx` extra; opening an
export is in [the parent folder](../README.md).
The recording of the example run is shared by the trackers, in
[tracker_export/](../../../../tracker_export/README.md).

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `ConceptTrackerOnnxExporter`: loads the checkpoint of the settings of a concept tracker with PyTorch and exports it. |
