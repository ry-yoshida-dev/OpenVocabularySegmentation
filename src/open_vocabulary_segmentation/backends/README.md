# backends

## Overview

The base classes of the image segmenters and the implementations of every interface of the package. Each implementation
takes the common settings of its interface, declares the backend it serves, checks the checkpoint's `model_type` before
loading (`Checkpoint`) and runs its model through a `TorchDevicePlacement`; SAM-family promptable segmenters run parts of
their model (`MaskDecoderParts`), by PyTorch or by the runtime of an export.

| Interface | SAM | SAM 2 | SAM 3 | EdgeTAM | Florence-2 |
| --------- | --- | ----- | ----- | ------- | ---------- |
| `OpenVocabularySegmenter` | `BoxPromptedSegmenter` | `BoxPromptedSegmenter` | `Sam3Segmenter` | `BoxPromptedSegmenter` | `Florence2Segmenter`, `Florence2ReferringSegmenter` |
| `PromptableSegmenter` | `SamPromptableSegmenter` | `Sam2PromptableSegmenter` | `Sam3PromptableSegmenter` | `EdgeTamPromptableSegmenter` | `Florence2PromptableSegmenter` |
| `AutomaticMaskGenerator` | yes | yes | yes | yes | - |
| `ObjectTracker` | - | `MemoryObjectTracker` | `MemoryObjectTracker` | `MemoryObjectTracker` | - |
| `ConceptTracker` | - | - | `Sam3ConceptTracker` | - | - |

Only the Enums naming the backends are imported eagerly: a loader imports the sub-package of the requested backend, so
importing `open_vocabulary_segmentation` loads no `transformers` model.

Export to ONNX Runtime and Triton sits with the code it exports: `export/` opens exports, and its `onnx/` folder writes
them. The exporters are imported from these folders only, so exports open and checkpoints run without what an export
needs:

| Exported | Exporter | Sub-package |
| -------- | -------- | ----------- |
| Promptable segmenters of the SAM families, also for box-prompted segmenters | `PromptableSegmenterOnnxExporter` | [mask_decoder/export/onnx/](./sam/mask_decoder/export/onnx/README.md) |
| SAM 3 concept segmentation | `Sam3ConceptOnnxExporter` | [sam3/concept_export/onnx/](./sam/models/sam3/concept_export/onnx/README.md) |
| Object trackers | `ObjectTrackerOnnxExporter` | [memory_tracker/export/onnx/](./sam/memory_tracker/export/onnx/README.md) |
| SAM 3 concept tracker | `ConceptTrackerOnnxExporter` | [sam3/concept_tracker_export/onnx/](./sam/models/sam3/concept_tracker_export/onnx/README.md) |

## Components

| Component | Description |
| --------- | ----------- |
| [segmenter.py](./segmenter.py) | `OpenVocabularySegmenter`: runtime-independent base with `segment`, `segment_images`, optional box exemplars, prompt kind validation and shared post-processing. |
| [promptable_segmenter.py](./promptable_segmenter.py) | `PromptableSegmenter`: runtime-independent base with `encode`, `segment`, `learn_appearance`, `locate`, mini-batching and prompt validation. |
| [families/](./families/README.md) | `SegmenterBackend`, `PromptableBackend` and `ObjectTrackerBackend`: the names of the backends to choose from. |
| [model_weights_serializer.py](./model_weights_serializer.py) | `ModelWeightsSerializer`: saves the configuration and the weights a model running exported parts keeps, and assigns them to a model rebuilt on the meta device. |
| [box_prompted/](./box_prompted/README.md) | `BoxPromptedSegmenter`: open-vocabulary detector boxes masked by a promptable segmenter (Grounded-SAM). |
| [sam/](./sam/README.md) | SAM, SAM 2, SAM 3 and EdgeTAM, and what they share. |
| [florence2/](./florence2/README.md) | Florence-2 detection + region segmentation, referring expression segmentation and box segmentation. |
