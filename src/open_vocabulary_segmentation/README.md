# open_vocabulary_segmentation

## Overview

Model-independent interfaces, settings and result types for open-vocabulary, promptable and video segmentation, the
YAML presets of every supported model, and the backends implementing the interfaces. Prompts of classes, devices and
detector settings are the types of `open_vocabulary_detector`, and runtimes and serving options those of
`inference_engine`, re-exported here. Images may be given as PIL images or as `image_container` containers.

## Components

| Component | Description |
| --------- | ----------- |
| [segmenter.py](./segmenter.py) | `OpenVocabularySegmenter`: runtime-independent base with `segment`, `segment_images`, optional box exemplars, prompt kind validation and shared post-processing. |
| [settings.py](./settings.py) | `SegmenterSettings`: backend, weights, thresholds, box detector and how the model runs (`execution`); `promptable_settings()` gives the settings of the promptable segmenter of a box-prompted backend. |
| [segmenter_loader.py](./segmenter_loader.py) | `SegmenterLoader`: loads the segmenter of `SegmenterSettings`, importing its backend only and refusing settings the backend cannot run before anything is downloaded. |
| [promptable/](./promptable/README.md) | `PromptableSegmenter`: segments the object of each point, box or mask prompt, reusing image encodings. |
| [object_prompt/](./object_prompt/README.md) | `ObjectPrompt` and `MaskLogits`: points, box and mask marking one object. |
| [exemplars/](./exemplars/README.md) | `BoxExemplars` and `ImageExemplars`: SAM 3 box exemplars of a concept. |
| [generation/](./generation/README.md) | `AutomaticMaskGenerator`: segments everything with a point grid over crops. |
| [video/](./video/README.md) | `ObjectTracker` and `ConceptTracker`: offline and streaming video tracking. |
| [results/](./results/README.md) | Result types of every interface and the mask tools they share. |
| [visualization/](./visualization/README.md) | `MaskOverlayRenderer`: draws every result type over its source image. |
| [image/](./image/README.md) | `ImageInput` and `RgbConverter`: accepted image types and their conversion. |
| [config/](./config/README.md) | YAML presets of every backend and interface. |
| [backends/](./backends/README.md) | The Enums of the backends to choose from, and the implementations of every interface for SAM, SAM 2, SAM 3, EdgeTAM and Florence-2, and their export to ONNX Runtime and Triton. |

## Examples

```python
segmenter = SegmenterLoader.load(settings)
result = segmenter.segment(image, Prompt.from_class_names(("cat", "dog")))

promptable = PromptableSegmenterLoader.load(
    PromptableSegmenterSettings(backend=PromptableBackend.SAM2, weights=WeightsSettings(name="sam2.1-hiera-tiny"))
)
objects = promptable.segment(image, [ObjectPrompt.from_coordinates(positive_points=[(420, 310)])])
```
