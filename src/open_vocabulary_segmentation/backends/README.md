# backends

## Overview

Concrete implementations of every interface of the package. Each implementation takes the common settings of its
interface, declares the backend it serves, checks the checkpoint's `model_type` before loading
(`CheckpointConfig`) and runs its model through a `TorchRuntime`; SAM-family promptable segmenters run graphs of their
model (`MaskDecoderTowers`), by PyTorch or by the runtime of an export.

| Interface | SAM | SAM 2 | SAM 3 | EdgeTAM | Florence-2 |
| --------- | --- | ----- | ----- | ------- | ---------- |
| `OpenVocabularySegmenter` | `BoxPromptedSegmenter` | `BoxPromptedSegmenter` | `Sam3Segmenter` | `BoxPromptedSegmenter` | `Florence2Segmenter`, `Florence2ReferringSegmenter` |
| `PromptableSegmenter` | `SamPromptableSegmenter` | `Sam2PromptableSegmenter` | `Sam3PromptableSegmenter` | `EdgeTamPromptableSegmenter` | `Florence2PromptableSegmenter` |
| `AutomaticMaskGenerator` | yes | yes | yes | yes | - |
| `ObjectTracker` | - | `MemoryObjectTracker` | `MemoryObjectTracker` | `MemoryObjectTracker` | - |
| `ConceptTracker` | - | - | `Sam3ConceptTracker` | - | - |

Nothing is imported eagerly: settings import only the sub-package of the requested backend, so importing
`open_vocabulary_segmentation` loads no `transformers` model.

Export to ONNX Runtime and Triton sits with the code it exports. The exporters are imported from these sub-packages only,
so that settings can be read and checkpoints run without what an export needs:

| Exported | Exporter | Sub-package |
| -------- | -------- | ----------- |
| Promptable segmenters of the SAM families, also for box-prompted segmenters | `PromptableSegmenterOnnxExporter` | [mask_decoder/export/](./mask_decoder/export/README.md) |
| SAM 3 concept segmentation | `Sam3ConceptOnnxExporter` | [sam3/concept_export/](./sam3/concept_export/README.md) |
| Object trackers | `TrackerOnnxExporter` | [memory_tracker/export/](./memory_tracker/export/README.md) |
| SAM 3 concept tracker | `ConceptTrackerOnnxExporter` | [sam3/concept_tracker_export/](./sam3/concept_tracker_export/README.md) |

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_config.py](./checkpoint_config.py) | `CheckpointConfig`: that of OpenVocabularyDetector, which reads the `model_type` of a checkpoint, with a check that it is an expected one. |
| [exported_model_weights.py](./exported_model_weights.py) | `ExportedModelWeights`: saves the configuration and the weights a model running exported graphs keeps, and assigns them to a model rebuilt on the meta device. |
| [tracker_export/](./tracker_export/README.md) | `RecordedGraphs`: what the exporters of the object and concept trackers share, recording an example run to trace the graphs on. |
| [mask_decoder/](./mask_decoder/README.md) | `MaskDecoderSegmenter`: shared prompt grouping, decoding and scoring of SAM-family promptable segmenters. |
| [box_prompted/](./box_prompted/README.md) | `BoxPromptedSegmenter`: open-vocabulary detector boxes masked by a promptable segmenter (Grounded-SAM). |
| [sam/](./sam/README.md) | SAM promptable segmenter. |
| [sam2/](./sam2/README.md) | SAM 2 / SAM 2.1 promptable segmenter. |
| [edgetam/](./edgetam/README.md) | EdgeTAM promptable segmenter, reusing the SAM 2 implementation. |
| [sam3/](./sam3/README.md) | SAM 3 concept segmentation (text, reference images, exemplars, semantics), promptable tracker and video concept tracker. |
| [memory_tracker/](./memory_tracker/README.md) | Video object tracker of SAM 2 and the SAM 3 tracker. |
| [florence2/](./florence2/README.md) | Florence-2 detection + region segmentation, referring expression segmentation and box segmentation. |
