# onnx

## Overview

Writes the vision, text and geometry encoders and the detector of a SAM 3 checkpoint as ONNX models, for ONNX
Runtime or a Triton server. It is imported from this folder only, since an export needs the `onnx` extra; opening an
export is in [the parent folder](../README.md).

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `Sam3ConceptOnnxExporter`: loads the checkpoint of the settings of a concept segmenter with PyTorch and exports it. |
| [source.py](./source.py) | `ConceptOnnxSource`: what InferenceEngine writes of a checkpoint: its models with their example inputs, the processor and the manifest. |
