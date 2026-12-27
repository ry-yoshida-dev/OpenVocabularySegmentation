# parts

## Overview

What the parts of every SAM-family model share. A part is a PyTorch module taking and returning named tensors, which
runs with PyTorch or is exported and run by ONNX Runtime or Triton. The parts themselves sit with their models, in
`sam`, `sam2`, `memory_tracker/parts` and `sam3/parts`.

## Components

| Component | Description |
| --------- | ----------- |
| [module.py](./module.py) | `SegmenterModule`: abstract module of one part, which names its inputs, outputs and dynamic axes, runs with PyTorch and gives the source of its export. |
| [image_encoder.py](./image_encoder.py) | `ImageEncoderModule`: base of the image encoders, from `pixel_values` to image features. |
| [model.py](./model.py) | `ModelParts`: base of the classes holding every part of one model. |
