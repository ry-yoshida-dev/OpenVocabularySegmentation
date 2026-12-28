# backends

## Overview

Concrete implementations of every interface of the package. Each implementation takes the common settings of its
interface, declares the backend it serves, checks the checkpoint's `model_type` before loading
(`Checkpoint`) and runs its model through a `TorchDevicePlacement`; SAM-family promptable segmenters run parts of their
model (`MaskDecoderParts`), by PyTorch or by the runtime of an export.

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
| Promptable segmenters of the SAM families, also for box-prompted segmenters | `PromptableSegmenterOnnxExporter` | [mask_decoder/export/onnx/](./mask_decoder/export/onnx/README.md) |
| SAM 3 concept segmentation | `Sam3ConceptOnnxExporter` | [sam3/concept_export/onnx/](./sam3/concept_export/onnx/README.md) |
| Object trackers | `ObjectTrackerOnnxExporter` | [memory_tracker/export/onnx/](./memory_tracker/export/onnx/README.md) |
| SAM 3 concept tracker | `ConceptTrackerOnnxExporter` | [sam3/concept_tracker_export/onnx/](./sam3/concept_tracker_export/onnx/README.md) |

## Components

| Component | Description |
| --------- | ----------- |
| [segmenter.py](./segmenter.py) | `SegmenterBackend`: open-vocabulary segmentation backends, whether they need a box detector and whether they are exported. |
| [promptable.py](./promptable.py) | `PromptableBackend`: promptable segmentation backends, the prompt elements each takes, its checkpoints, the catalog of those declared, and its segmenter class. |
| [object_tracker.py](./object_tracker.py) | `ObjectTrackerBackend`: object tracking backends, their checkpoints and the catalog of those declared. |
| [prompt_element.py](./prompt_element.py) | `PromptElement`: point, box, mask and appearance, the elements a promptable backend may take. |
| [checkpoint.py](./checkpoint.py) | `Checkpoint`: a checkpoint or export directory whose use has been checked, with its license; checks its `model_type` and loads its model and processor. |
| [parts/](./parts/README.md) | `SegmenterModule`, `ImageEncoderModule` and `ModelParts`: what the parts of every SAM-family model share. |
| [export_manifest.py](./export_manifest.py) | `SegmenterExportManifest`: base of the manifests of the exports, which checks that an export was made for the runtime of the settings and opens its parts. |
| [model_weights_serializer.py](./model_weights_serializer.py) | `ModelWeightsSerializer`: saves the configuration and the weights a model running exported parts keeps, and assigns them to a model rebuilt on the meta device. |
| [tracker_export/](./tracker_export/README.md) | `RecordedParts` and `TrackerOnnxSource`: what the exporters of the object and concept trackers share, recording an example run to trace the parts on. |
| [mask_decoder/](./mask_decoder/README.md) | `MaskDecoderSegmenter`: shared prompt grouping, decoding and scoring of SAM-family promptable segmenters. |
| [box_prompted/](./box_prompted/README.md) | `BoxPromptedSegmenter`: open-vocabulary detector boxes masked by a promptable segmenter (Grounded-SAM). |
| [sam/](./sam/README.md) | SAM promptable segmenter. |
| [sam2/](./sam2/README.md) | SAM 2 / SAM 2.1 promptable segmenter. |
| [edgetam/](./edgetam/README.md) | EdgeTAM promptable segmenter, reusing the SAM 2 implementation. |
| [sam3/](./sam3/README.md) | SAM 3 concept segmentation (text, reference images, exemplars, semantics), promptable tracker and video concept tracker. |
| [memory_tracker/](./memory_tracker/README.md) | Video object tracker of SAM 2 and the SAM 3 tracker. |
| [florence2/](./florence2/README.md) | Florence-2 detection + region segmentation, referring expression segmentation and box segmentation. |
