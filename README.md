# OpenVocabularySegmentation

## Overview

`open_vocabulary_segmentation` puts the segmentation models of Hugging Face `transformers` behind a few
model-independent interfaces: every instance of the classes of a text or visual prompt (`OpenVocabularySegmenter`),
the object marked by points, a box, a mask or a reference mask on another image (`PromptableSegmenter`), everything in
an image (`AutomaticMaskGenerator`), and objects or concepts through a video (`ObjectTracker`, `ConceptTracker`).
Models are swapped by configuration only: each interface is built from a settings dataclass, normally loaded from a
YAML preset under [config/](src/open_vocabulary_segmentation/config/README.md), and returns the same result types for
every backend. The promptable SAM-family segmenters (SAM, SAM 2, the SAM 3 tracker and EdgeTAM), the box-prompted
segmenters built on them, SAM 3 concept segmentation and concept tracking, and the SAM 2, SAM 3 and EdgeTAM video
trackers also run on ONNX Runtime or a Triton Inference Server once [exported](src/open_vocabulary_segmentation/backends/README.md),
with the same code and results.

| Backend | Models | Presets | Interfaces |
| ------- | ------ | ------- | ---------- |
| `sam` | Segment Anything | `vit_base`, `vit_large`, `vit_huge` | promptable, mask generation, open-vocabulary with a box detector |
| `sam2` | SAM 2.1 | `hiera_tiny`, `hiera_small`, `hiera_base_plus`, `hiera_large` | promptable, mask generation, object tracking, open-vocabulary with a box detector |
| `sam3` | SAM 3 | `original` | open-vocabulary (text, visual, box exemplars, semantic maps), promptable, mask generation, object and concept tracking |
| `sam3` | SAM 3-LiteText | `litetext_s0`, `litetext_s1`, `litetext_l` | open-vocabulary |
| `edgetam` | EdgeTAM | `original` | promptable, mask generation, object tracking, open-vocabulary with a box detector |
| `florence2`, `florence2_referring` | Florence-2 | `base`, `base_ft`, `large`, `large_ft` | open-vocabulary (every instance, referring expressions), promptable from boxes |

Box detectors are the models of [OpenVocabularyDetector](https://github.com/ry-yoshida-dev/OpenVocabularyDetector)
(Grounded-SAM style, e.g. Grounding DINO + SAM 2.1). SAM 3.1 and SAM-HQ are not supported, since `transformers`
cannot load or correctly run their published checkpoints. Module details are in
[src/open_vocabulary_segmentation/](src/open_vocabulary_segmentation/README.md).

## Installation

```bash
pip install open-vocabulary-segmentation --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
pip install "open-vocabulary-segmentation[edgetam]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # timm, for EdgeTAM's image encoder
pip install "open-vocabulary-segmentation[kernels]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # SAM 3 video mask post-processing
pip install "open-vocabulary-segmentation[onnx]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # ONNX export and ONNX Runtime; use onnxruntime-gpu>=1.32 instead of onnxruntime for CUDA and TensorRT
pip install "open-vocabulary-segmentation[onnx,triton]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # also the Triton Inference Server client
```

`facebook/sam3` is gated on the Hugging Face Hub: request access and run `hf auth login` before first use.

## Usage

Any backend from a preset, built with [DictConfigHandler](https://github.com/ry-yoshida-dev/DictConfigHandler) (not a
dependency of this package):

```python
from dictconfig_handler import DictConfigHandler
from omegaconf import OmegaConf

from open_vocabulary_segmentation import Prompt, SegmenterSettings

preset_path = "src/open_vocabulary_segmentation/config/sam2/hiera_tiny.yaml"
settings = DictConfigHandler(cfg=OmegaConf.load(preset_path)).build_dataclass(SegmenterSettings, key="segmenter")
segmenter = settings.build()
result = segmenter.segment(image, Prompt.from_texts({"car": ("car", "taxi"), "person": ("person",)}))
person_mask = result.class_mask("person")
```

Interactive segmentation: encode once, click, refine, or find an object shown on a reference image:

```python
from image_container import BinaryImage

from open_vocabulary_segmentation import ObjectPrompt, PromptableBackend, PromptableSegmenterSettings

segmenter = PromptableSegmenterSettings(
    backend=PromptableBackend.SAM2, weights_path="facebook/sam2.1-hiera-large"
).build()
encoding = segmenter.encode(image)
result = segmenter.segment(encoding, [ObjectPrompt.from_coordinates(positive_points=[(420, 310)])])
refined = segmenter.segment(encoding, [result[0].refine()])

appearance = segmenter.learn_appearance(reference_image, BinaryImage(value=reference_mask))
found = segmenter.segment(encoding, segmenter.locate(encoding, [appearance]))
```

Export a promptable SAM-family checkpoint to ONNX once, then segment with ONNX Runtime, or serve it from Triton; the
export directory keeps the processor the client needs:

```python
import dataclasses
from pathlib import Path

from open_vocabulary_segmentation import OnnxExportSettings, RuntimeKind, TritonProtocol
from open_vocabulary_segmentation.backends.mask_decoder.export import PromptableSegmenterOnnxExporter

settings = PromptableSegmenterSettings(backend=PromptableBackend.SAM2, weights_path="facebook/sam2.1-hiera-large")
PromptableSegmenterOnnxExporter().export(settings, Path("exports/sam2"))
segmenter = dataclasses.replace(
    settings, weights_path="exports/sam2", execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX)
).build()

PromptableSegmenterOnnxExporter().export(
    settings,
    Path("exports/sam2_triton"),
    OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="sam2"),
)
# tritonserver --model-repository=exports/sam2_triton/model_repository
segmenter = dataclasses.replace(
    settings,
    weights_path="exports/sam2_triton",
    execution=dataclasses.replace(
        settings.execution, runtime=RuntimeKind.TRITON, triton_url="localhost:8001", triton_protocol=TritonProtocol.GRPC
    ),
).build()
```

`SegmenterSettings` of SAM 3 are exported by `Sam3ConceptOnnxExporter` as vision, text, geometry and detector graphs.
Box-prompted backends run the export of their promptable segmenter, made by `PromptableSegmenterOnnxExporter` from
`settings.promptable_settings()`:

```python
from open_vocabulary_segmentation.backends.sam3.concept_export import Sam3ConceptOnnxExporter

concept = SegmenterSettings(
    backend=SegmenterBackend.SAM3,
    weights_path="vil-uob/sam3-litetext-s0",
    thresholds=SegmentationThresholds(confidence_threshold=0.5, nms_iou_threshold=0.5),
)
Sam3ConceptOnnxExporter().export(concept, Path("exports/sam3"))
segmenter = dataclasses.replace(
    concept, weights_path="exports/sam3", execution=dataclasses.replace(concept.execution, runtime=RuntimeKind.ONNX)
).build()
```

Video tracking:

```python
from open_vocabulary_segmentation import ObjectTrackerSettings, TrackerBackend

tracker = ObjectTrackerSettings(backend=TrackerBackend.SAM2, weights_path="facebook/sam2.1-hiera-tiny").build()
session = tracker.start_session(frames)
session.prompt_object(0, 1, ObjectPrompt.from_coordinates(box_xyxy=(50, 60, 300, 400)))
for frame in session.propagate():
    print(frame.frame_index, frame.object(1).area)
```

`TrackerOnnxExporter` exports trackers the same way: the image encoder, mask decoder heads, memory attention and memory encoder become graphs,
and the export directory keeps the processor and the small rest of the model:

```python
from open_vocabulary_segmentation.backends.memory_tracker.export import TrackerOnnxExporter

settings = ObjectTrackerSettings(backend=TrackerBackend.SAM2, weights_path="facebook/sam2.1-hiera-tiny")
TrackerOnnxExporter().export(settings, Path("exports/sam2_tracker"))
tracker = dataclasses.replace(
    settings,
    weights_path="exports/sam2_tracker",
    execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX),
).build()
```

`ConceptTrackerOnnxExporter` exports SAM 3 video as the concept graphs (with the tracker neck in the vision graph) plus the
tracker graphs, keeping only the small heads of its tracker as weights.

Command-line examples for every interface are in [examples/](examples/README.md).

## Development

Unit tests run offline; `--run-slow` adds tests of every interface on the real checkpoints:

```bash
uv sync --all-extras
pytest --run-slow
```
