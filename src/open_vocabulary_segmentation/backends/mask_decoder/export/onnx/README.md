# onnx

## Overview

Writes the image encoder and mask decoders of a SAM-family checkpoint as ONNX models, for ONNX
Runtime or a Triton server. It is imported from this folder only, since an export needs the `onnx` extra; opening an
export is in [the parent folder](../README.md).

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `PromptableSegmenterOnnxExporter`: loads the checkpoint of the settings of a promptable segmenter with PyTorch and exports it. |
| [source.py](./source.py) | `PromptableOnnxSource`: what InferenceEngine writes of a checkpoint: its models with their example inputs, the processor and the manifest. |
