# OpenVocabularySegmentation

## Overview

`open_vocabulary_segmentation` puts the segmentation models of Hugging Face `transformers` behind a few
model-independent interfaces: every instance of the classes of a text or visual prompt (`OpenVocabularySegmenter`),
the object marked by points, a box, a mask or a reference mask on another image (`PromptableSegmenter`), everything in
an image (`AutomaticMaskGenerator`), and objects or concepts through a video (`ObjectTracker`, `ConceptTracker`).
Models are swapped by configuration only: a loader per interface reads its settings dataclass, normally built from a
YAML preset under [config/](src/open_vocabulary_segmentation/config/README.md), and every backend returns the same
result types. The promptable SAM-family segmenters (SAM, SAM 2, the SAM 3 tracker and EdgeTAM), the box-prompted
segmenters built on them, SAM 3 concept segmentation and concept tracking, and the SAM 2, SAM 3 and EdgeTAM video
trackers also run on ONNX Runtime or a Triton Inference Server once [exported](src/open_vocabulary_segmentation/backends/README.md),
with the same code and results.

| Interface | Settings | Loader |
| --------- | -------- | ------ |
| `OpenVocabularySegmenter` | `SegmenterSettings` | `load_segmenter` |
| `PromptableSegmenter` | `PromptableSegmenterSettings` | `load_promptable_segmenter` |
| `AutomaticMaskGenerator` | `MaskGeneratorSettings` | `MaskGeneratorLoader` |
| `ObjectTracker` | `ObjectTrackerSettings` | `ObjectTrackerLoader` |
| `ConceptTracker` | `ConceptTrackerSettings` | `ConceptTrackerLoader` |

| Backend | Models | Presets | Interfaces |
| ------- | ------ | ------- | ---------- |
| `sam` | Segment Anything | `vit_base`, `vit_large`, `vit_huge` | promptable, mask generation, open-vocabulary with a box detector |
| `sam2` | SAM 2.1 | `hiera_tiny`, `hiera_small`, `hiera_base_plus`, `hiera_large` | promptable, mask generation, object tracking, open-vocabulary with a box detector |
| `sam3` | SAM 3 | `original` | open-vocabulary (text, visual, box exemplars, semantic maps), promptable, mask generation, object and concept tracking |
| `sam3` | SAM 3.1 | `v3_1` | open-vocabulary (text, visual, box exemplars, semantic maps), promptable, mask generation, object tracking (`sam31-tracking` extra, PyTorch only) |
| `sam3` | SAM 3-LiteText | `litetext_s0`, `litetext_s1`, `litetext_l` | open-vocabulary |
| `edgetam` | EdgeTAM | `original` | promptable, mask generation, object tracking, open-vocabulary with a box detector |
| `florence2`, `florence2_referring` | Florence-2 | `base`, `base_ft`, `large`, `large_ft` | open-vocabulary (every instance, referring expressions), promptable from boxes |

Box detectors are the models of [OpenVocabularyDetector](https://github.com/ry-yoshida-dev/OpenVocabularyDetector)
(Grounded-SAM style, e.g. Grounding DINO + SAM 2.1). SAM-HQ is not supported, since `transformers` cannot run it, nor is
concept tracking with SAM 3.1. Module details are in
[src/open_vocabulary_segmentation/](src/open_vocabulary_segmentation/README.md).

## Installation

```bash
uv pip install open-vocabulary-segmentation --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
uv pip install "open-vocabulary-segmentation[edgetam]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # timm, for EdgeTAM's image encoder
uv pip install "open-vocabulary-segmentation[sam31-tracking]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # object tracking with SAM 3.1, under the SAM License
uv pip install "open-vocabulary-segmentation[kernels]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # SAM 3 video mask post-processing
uv pip install "open-vocabulary-segmentation[onnx]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # ONNX export and ONNX Runtime; use onnxruntime-gpu>=1.32 instead of onnxruntime for CUDA and TensorRT
uv pip install "open-vocabulary-segmentation[onnx,triton]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # also the Triton Inference Server client
```

`facebook/sam3` and `facebook/sam3.1` are gated on the Hugging Face Hub: request access and run `hf auth login` before
first use. SAM 3.1 is published as a pickle, so its settings need `weights.is_pickle_allowed: true`.

## Usage

Any backend from a preset, built with [DictConfigHandler](https://github.com/ry-yoshida-dev/DictConfigHandler) (not a
dependency of this package):

```python
from dictconfig_handler import DictConfigHandler
from omegaconf import OmegaConf

from open_vocabulary_segmentation import Prompt, SegmenterSettings, load_segmenter

preset_path = "src/open_vocabulary_segmentation/config/sam2/hiera_tiny.yaml"
settings = DictConfigHandler(cfg=OmegaConf.load(preset_path)).build_dataclass(SegmenterSettings, key="segmenter")
segmenter = load_segmenter(settings)
result = segmenter.segment(image, Prompt.from_texts({"car": ("car", "taxi"), "person": ("person",)}))
person_mask = result.class_mask("person")
```

Interactive segmentation: encode once, click, refine, or find an object shown on a reference image:

```python
from image_container import BinaryImage
from model_downloader import WeightsSettings

from open_vocabulary_segmentation import (
    ObjectPrompt,
    PromptableBackend,
    PromptableSegmenterSettings,
    load_promptable_segmenter,
)

settings = PromptableSegmenterSettings(
    backend=PromptableBackend.SAM2, weights=WeightsSettings(name="sam2.1-hiera-large")
)
segmenter = load_promptable_segmenter(settings)
encoding = segmenter.encode(image)
result = segmenter.segment(encoding, [ObjectPrompt.from_coordinates(positive_points=[(420, 310)])])
refined = segmenter.segment(encoding, [result[0].refine()])

appearance = segmenter.learn_appearance(reference_image, BinaryImage(value=reference_mask))
found = segmenter.segment(encoding, segmenter.locate(encoding, [appearance]))
```

Every settings class names its checkpoint in `weights`, the `WeightsSettings` of
[ModelDownloader](https://github.com/ry-yoshida-dev/ModelDownloader): one the package declares, pinned to a commit and
verified, or any other Hub repository or folder. Every loaded model has the `license` it runs under; a box-prompted
segmenter combines those of its detector and its segmenter. Give the loader a downloader with a use policy to refuse
weights whose license does not permit the use, before they are downloaded:

```python
from license_kit import IntendedUse, UsePolicy
from model_downloader import ModelDownloader

use = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=False,
    is_redistributed=False,
    is_offered_over_network=False,
)
segmenter = load_promptable_segmenter(settings, ModelDownloader(use_policy=UsePolicy(intended_use=use)))
print(segmenter.license)
```

Every settings class has an `execution`, the `RuntimeSettings` of
[InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine): device, precision, batch size, and PyTorch, ONNX
Runtime or Triton. Export a promptable SAM-family checkpoint to ONNX once, then segment with ONNX Runtime, or serve it
from Triton; the export directory keeps the processor the client needs:

```python
import dataclasses
from pathlib import Path

from open_vocabulary_segmentation import OnnxExportSettings, RuntimeKind, RuntimeSettings, TritonProtocol
from open_vocabulary_segmentation.backends.sam.mask_decoder.export.onnx import PromptableSegmenterOnnxExporter

onnx = RuntimeSettings(runtime=RuntimeKind.ONNX)
PromptableSegmenterOnnxExporter().export(settings, Path("exports/sam2"))
segmenter = load_promptable_segmenter(
    dataclasses.replace(settings, weights=WeightsSettings(name="exports/sam2"), execution=onnx)
)

PromptableSegmenterOnnxExporter().export(
    settings,
    Path("exports/sam2_triton"),
    OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="sam2"),
)
# tritonserver --model-repository=exports/sam2_triton/model_repository
triton = RuntimeSettings(runtime=RuntimeKind.TRITON, triton_url="localhost:8001", triton_protocol=TritonProtocol.GRPC)
segmenter = load_promptable_segmenter(
    dataclasses.replace(settings, weights=WeightsSettings(name="exports/sam2_triton"), execution=triton)
)
```

`SegmenterSettings` of SAM 3 are exported by `Sam3ConceptOnnxExporter` as vision, text, geometry and detector parts.
Box-prompted backends run the export of their promptable segmenter, made by `PromptableSegmenterOnnxExporter` from
`settings.promptable_settings()`:

```python
from open_vocabulary_segmentation import DetectionThresholds, SegmenterBackend
from open_vocabulary_segmentation.backends.sam.models.sam3.concept_export.onnx import Sam3ConceptOnnxExporter

concept = SegmenterSettings(
    backend=SegmenterBackend.SAM3,
    weights=WeightsSettings(name="vil-uob/sam3-litetext-s0"),
    thresholds=DetectionThresholds(confidence_threshold=0.5, nms_iou_threshold=0.5),
)
Sam3ConceptOnnxExporter().export(concept, Path("exports/sam3"))
segmenter = load_segmenter(dataclasses.replace(concept, weights=WeightsSettings(name="exports/sam3"), execution=onnx))
```

Video tracking:

```python
from open_vocabulary_segmentation import ObjectTrackerLoader, ObjectTrackerSettings, ObjectTrackerBackend

settings = ObjectTrackerSettings(backend=ObjectTrackerBackend.SAM2, weights=WeightsSettings(name="sam2.1-hiera-tiny"))
tracker = ObjectTrackerLoader.load(settings)
session = tracker.start_session(frames)
session.prompt_object(0, 1, ObjectPrompt.from_coordinates(box_xyxy=(50, 60, 300, 400)))
for frame in session.propagate():
    print(frame.frame_index, frame.object(1).area)
```

`ObjectTrackerOnnxExporter` exports trackers the same way: the image encoder, mask decoder heads, memory attention and memory
encoder become parts, and the export directory keeps the processor and the small rest of the model:

```python
from open_vocabulary_segmentation.backends.sam.memory_tracker.export.onnx import ObjectTrackerOnnxExporter

ObjectTrackerOnnxExporter().export(settings, Path("exports/sam2_tracker"))
tracker = ObjectTrackerLoader.load(
    dataclasses.replace(settings, weights=WeightsSettings(name="exports/sam2_tracker"), execution=onnx)
)
```

`ConceptTrackerOnnxExporter` exports SAM 3 video as the concept parts (with the tracker neck in the vision part) plus the
tracker parts, keeping only the small heads of its tracker as weights.

Command-line examples for every interface are in [examples/](examples/README.md).

## License

The package is under the [MIT License](LICENSE). The `sam31-tracking` extra installs
[sam31-tracker](https://github.com/ry-yoshida-dev/sam31-tracker), which is a derivative work of Meta's SAM 3 under the
[SAM License](https://github.com/ry-yoshida-dev/sam31-tracker/blob/main/LICENSE); it forbids some uses and has to be passed
on under the same license. No other extra installs it. Model weights have licenses of their own.

## Development

Unit tests run offline; `--run-slow` adds tests of every interface on the real checkpoints:

```bash
uv sync --all-extras
pytest --run-slow
```
