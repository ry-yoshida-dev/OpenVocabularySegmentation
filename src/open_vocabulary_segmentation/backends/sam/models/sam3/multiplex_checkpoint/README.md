# multiplex_checkpoint

## Overview

Loads SAM 3.1 (`facebook/sam3.1`) into the SAM 3 models of `transformers`. Meta publishes its weights as one pickle for
its own code, `sam3.1_multiplex.pt`, next to the configuration and processor files of SAM 3. Each time a model is loaded,
the tensors are renamed, split and joined in memory to the checkpoint layout of `facebook/sam3`; they stay mapped from
the pickle, and nothing is written to the disk.

- **Every tensor is accounted for**: it matches a rule of `TENSOR_RULES` or a pattern of `UNUSED_TENSORS`, and every
  weight of the model must be found; anything else raises.
- **What differs from SAM 3**: the feature pyramids have three levels instead of four, the fourth being one SAM 3 does not
  use, and promptable segmentation has a pyramid of its own.
- **What is left out**: the tracker, which follows up to 16 objects at once with weights `transformers` has no model for,
  the point prompts of concepts, and the rotary position tables, which are computed.
- **The pickle** is read only if `weights.is_pickle_allowed` is set, once `ModelDownloader`'s scan finds nothing but
  tensors in it, and with `weights_only=True`.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint.py](./checkpoint.py) | `MultiplexCheckpoint`: recognizes a SAM 3.1 checkpoint by its weights file, loads its detector and promptable model, and refuses to track with it. |
| [tensor_converter.py](./tensor_converter.py) | `TensorConverter`: converts all tensors, refusing unknown ones. |
| [tensor_rule.py](./tensor_rule.py) | `TensorRule`: where the tensors of one name pattern go. |
| [tensor_layout.py](./tensor_layout.py) | `TensorLayout`: how a tensor holds the weights, such as three stacked projections. |
| [tensor_names.py](./tensor_names.py) | `TENSOR_RULES` and `UNUSED_TENSORS`: the names of the checkpoint. |

## Examples

```python
if MultiplexCheckpoint.is_present_in(checkpoint):
    detector = MultiplexCheckpoint(checkpoint).load_detector()
```
