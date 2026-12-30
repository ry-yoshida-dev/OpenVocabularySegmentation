# network

> Derivative work of [SAM 3](https://github.com/facebookresearch/sam3) by Meta under the [SAM License](../LICENSE); see
> [NOTICE](../NOTICE).

## Overview

The model that tracks the objects of one bucket, without any state: what is remembered comes in as a `MemoryWindow`, and
what to remember goes out as tensors. The image backbone and the segmentation of prompts are models of `transformers`; the
rest is written here, since `transformers` has no model for it.

## Components

| Component | Description |
| --------- | ----------- |
| [tracker_model.py](./tracker_model.py) | `MultiplexTrackerModel`: the whole model, loaded from a SAM 3.1 checkpoint. |
| [tensor_names.py](./tensor_names.py) | `TRACKER_RULES`: which weight each tracker tensor of the checkpoint is. |
| [prompt_network.py](./prompt_network.py) | `PromptNetwork`: encodes frames, and segments an object from points, a box or a mask. |
| [propagation_network.py](./propagation_network.py) | `PropagationNetwork`: tracks a bucket through a frame, and encodes its masks for the memory. |
| [frame_features.py](./frame_features.py) | `FrameFeatures`: feature pyramid of one frame. |
| [memory_window.py](./memory_window.py) | `MemoryWindow`: what a frame attends to. |
| [memory_attention.py](./memory_attention.py) | `MemoryAttention`: conditions the features of a frame on the memory. |
| [memory_attention_layer.py](./memory_attention_layer.py) | `MemoryAttentionLayer`: one layer of it. |
| [rotary_attention.py](./rotary_attention.py) | `RotaryAttention`: attention with rotary positions, in blocks of queries on MPS. |
| [propagation_mask_decoder.py](./propagation_mask_decoder.py) | `PropagationMaskDecoder`: masks of all 16 slots at once. |
| [mask_memory_encoder.py](./mask_memory_encoder.py) | `MaskMemoryEncoder`: masks of all 16 slots as one mask memory. |
| [object_pointers.py](./object_pointers.py) | `ObjectPointers`: object pointers from the tokens of the mask decoders. |
| [object_masks.py](./object_masks.py) | `ObjectMasks`: predicted masks, presence and pointers. |
