# OpenVocabularySegmentation

## Overview

`open_vocabulary_segmentation` puts the segmentation models of Hugging Face `transformers` behind a few
model-independent interfaces: every instance of the classes of a text or visual prompt (`OpenVocabularySegmenter`),
the object marked by points, a box, a mask or a reference mask on another image (`PromptableSegmenter`), everything in
an image (`AutomaticMaskGenerator`), and objects or concepts through a video (`ObjectTracker`, `ConceptTracker`).
Models are swapped by configuration only: each interface is built from a settings dataclass, normally loaded from a
YAML preset under [config/](src/open_vocabulary_segmentation/config/README.md), and returns the same result types for
every backend.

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
pip install -e .
pip install -e ".[edgetam]"  # timm, for EdgeTAM's image encoder
pip install -e ".[kernels]"  # SAM 3 video mask post-processing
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

Video tracking:

```python
from open_vocabulary_segmentation import ObjectTrackerSettings, TrackerBackend

tracker = ObjectTrackerSettings(backend=TrackerBackend.SAM2, weights_path="facebook/sam2.1-hiera-tiny").build()
session = tracker.start_session(frames)
session.prompt_object(0, 1, ObjectPrompt.from_coordinates(box_xyxy=(50, 60, 300, 400)))
for frame in session.propagate():
    print(frame.frame_index, frame.object(1).area)
```

Command-line examples for every interface are in [examples/](examples/README.md).

## Development

Unit tests run offline; `--run-slow` adds tests of every interface on the real checkpoints:

```bash
pip install -e ".[dev]"
pytest --run-slow
```
