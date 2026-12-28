# open_vocabulary_segmentation

## Overview

Model-independent interfaces, settings and result types for open-vocabulary, promptable and video segmentation, the
YAML presets of every supported model, and the backends implementing the interfaces. Prompts of classes, devices and
detector settings are the types of `open_vocabulary_detector`, and runtimes and serving options those of
`inference_engine`, re-exported here. Images may be given as PIL images or as `image_container` containers;
transparent pixels are composited over white, and grayscale images of more than 8 bits are stretched from their
minimum to their maximum onto 8 bits.

## Components

| Component | Description |
| --------- | ----------- |
| [settings/](./settings/README.md) | `SegmenterSettings` and `PromptableSegmenterSettings`: what the loaders of the image segmenters read. |
| [prompt/](./prompt/README.md) | `ObjectPrompt`: points, box and mask marking one object; `ImageExemplars`: SAM 3 box exemplars of a concept. |
| [preprocessing/](./preprocessing/README.md) | `CropBox` and `ImageCrop`: crops with point grids; `ModelInputPlacement`: prompts in the model input; `VideoFrameConverter`: RGB frames of a video. |
| [postprocessing/](./postprocessing/README.md) | `AutomaticMaskGenerator`: segments everything with a point grid over crops; `BoxSuppressor`, `CropMerger` and `RegionCleaner`: deduplication, merging and cleanup of its masks. |
| [video/](./video/README.md) | `ObjectTracker` and `ConceptTracker`: offline and streaming video tracking. |
| [results/](./results/README.md) | Result types of every interface and the mask tools they share. |
| [visualization/](./visualization/README.md) | `MaskOverlayRenderer`: draws every result type over its source image. |
| [config/](./config/README.md) | YAML presets of every backend and interface. |
| [loading/](./loading/README.md) | `load_segmenter`, `load_promptable_segmenter`, and `Checkpoint`: a checkpoint whose use has been checked, and how its model and processor are loaded. |
| [export/](./export/README.md) | `ExportedSegmenterModels`: what the exports of every segmenter and tracker share. |
| [backends/](./backends/README.md) | `OpenVocabularySegmenter` and `PromptableSegmenter`, the backends to choose from, and the implementations of every interface for SAM, SAM 2, SAM 3, EdgeTAM and Florence-2, with their export to ONNX Runtime and Triton. |

## Examples

```python
segmenter = load_segmenter(settings)
result = segmenter.segment(image, Prompt.from_class_names(("cat", "dog")))

promptable = load_promptable_segmenter(
    PromptableSegmenterSettings(backend=PromptableBackend.SAM2, weights=WeightsSettings(name="sam2.1-hiera-tiny"))
)
objects = promptable.segment(image, [ObjectPrompt.from_coordinates(positive_points=[(420, 310)])])
```
