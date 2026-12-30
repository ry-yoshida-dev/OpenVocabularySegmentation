# multiplex_checkpoint

## Overview

Loads SAM 3.1 (`facebook/sam3.1`) into the SAM 3 models of `transformers`. Meta publishes its weights as one pickle for
its own code, `sam3.1_multiplex.pt`, next to the configuration and processor files of SAM 3. Each time a model is loaded,
the tensors are renamed, split and joined in memory to the checkpoint layout of `facebook/sam3`; they stay mapped from
the pickle, and nothing is written to the disk.

- **Every tensor is accounted for**: it matches a rule of `TENSOR_RULES` or a pattern of `UNUSED_TENSORS` or
  `TRACKER_TENSORS`, and every weight of the model must be found; anything else raises.
- **What differs from SAM 3**: the feature pyramids have three levels instead of four, the fourth being one SAM 3 does not
  use, and promptable segmentation has a pyramid of its own.
- **What is left out**: the point prompts of concepts, and the rotary position tables, which are computed. The tensors of
  the tracker, which `transformers` has no model for, are read by [multiplex_tracker/](../multiplex_tracker/README.md).
- **The pickle** is read only if `weights.is_pickle_allowed` is set, once `ModelDownloader`'s scan finds nothing but
  tensors in it, and with `weights_only=True`.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint.py](./checkpoint.py) | `MultiplexCheckpoint`: recognizes a SAM 3.1 checkpoint by its weights file, loads its detector, promptable model, configurations and tensors, and refuses the tasks SAM 3.1 is not supported for. |
| [tensor_converter.py](./tensor_converter.py) | `TensorConverter`: converts all tensors, refusing unknown ones. |
| [tensor_rule.py](./tensor_rule.py) | `TensorRule`: where the tensors of one name pattern go. |
| [tensor_layout.py](./tensor_layout.py) | `TensorLayout`: how a tensor holds the weights, such as three stacked projections. |
| [tensor_names.py](./tensor_names.py) | `TENSOR_RULES`, `TRACKER_TENSORS` and `UNUSED_TENSORS`: the names of the checkpoint. |

## Examples

```python
if MultiplexCheckpoint.is_present_in(checkpoint):
    detector = MultiplexCheckpoint(checkpoint).load_detector()
```
