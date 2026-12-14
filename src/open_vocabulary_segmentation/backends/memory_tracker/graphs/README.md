# graphs

## Overview

The heavy modules of the SAM 2, SAM 3 tracker and EdgeTAM video models as graphs, run by PyTorch or exported: the
PyTorch modules wrapping the modules of the `transformers` model are the graphs exported. `MemoryTrackerTowers.install`
puts adapters in their place in the model, so the model keeps its session, its choice of memory frames and object
pointers, their temporal encoding, the prompt encoder and the small heads, and tracks exactly as it does alone.

- **Vision**: `pixel_values` in, the two projected high-resolution maps, the main features and their position
  encodings out, as `get_image_features` returns them. A model without its own vision encoder (the tracker of SAM 3
  video) has no vision graph: its owner supplies the features.
- **Mask decoder**: the frame features and the prompt embeddings in, mask logits, predicted IoU, output tokens and
  object score logits out; one graph per mask head.
- **Memory attention**: the main features of the current frame, the spatial memory with one axis per memory frame and
  the object pointers in, the conditioned features out. Frame and pointer counts are tensor shapes, so they stay
  dynamic in an exported graph.
- **Memory encoder**: the main features of a frame and the scaled mask probabilities of its objects in, the spatial
  memory and its position encoding out.

The memory attention is exported inside `ExportableRotaryEncoding`, which replaces the rotary encoding functions of the
`transformers` models by equal ones that `torch.export` traces with dynamic memory frame and pointer counts.

## Components

| Component | Description |
| --------- | ----------- |
| [vision_graph.py](./vision_graph.py) | `TrackerVisionGraph`: the image encoder and the projections of the high-resolution maps. |
| [mask_decoder_graph.py](./mask_decoder_graph.py) | `TrackerMaskDecoderGraph`: the mask decoder with one mask head. |
| [memory_attention_graph.py](./memory_attention_graph.py) | `MemoryAttentionGraph`: the memory attention, on memory split by frame. |
| [memory_encoder_graph.py](./memory_encoder_graph.py) | `MemoryEncoderGraph`: the memory encoder. |
| [modules.py](./modules.py) | `MemoryTrackerModules`: the PyTorch modules of the five graphs, wrapping one video model. |
| [towers.py](./towers.py) | `MemoryTrackerTowers`: the five graphs, run by any `GraphRuntime`, and their installation in a model. |
| [exportable_rotary_encoding.py](./exportable_rotary_encoding.py) | `ExportableRotaryEncoding`: the rotary encoding of the memory attention in a traceable form, during export. |
| [graph_adapter.py](./graph_adapter.py) | `GraphAdapter`: runs a graph and returns its outputs on the device and in the dtype of the model. |
| [image_features_adapter.py](./image_features_adapter.py) | `ImageFeaturesAdapter`: stands in for `get_image_features`. |
| [image_features.py](./image_features.py) | `TrackerImageFeatures`: the image features as `get_image_features` returns them. |
| [mask_decoder_adapter.py](./mask_decoder_adapter.py) | `MaskDecoderAdapter`: stands in for the mask decoder, keeping its projections of the high-resolution maps. |
| [memory_attention_adapter.py](./memory_attention_adapter.py) | `MemoryAttentionAdapter`: stands in for the memory attention, splitting the memory by frame. |
| [memory_encoder_adapter.py](./memory_encoder_adapter.py) | `MemoryEncoderAdapter`: stands in for the memory encoder, expanding features given once for every object. |
