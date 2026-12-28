# sam

## Overview

The SAM family. The models are in `models/`; the other folders hold what several of them share.

## Components

| Component | Description |
| --------- | ----------- |
| [models/](./models/README.md) | SAM, SAM 2, SAM 3 and EdgeTAM, one folder each. |
| [mask_decoder/](./mask_decoder/README.md) | `MaskDecoderSegmenter`: shared prompt grouping, decoding and scoring of SAM-family promptable segmenters. |
| [memory_tracker/](./memory_tracker/README.md) | Video object tracker of SAM 2 and the SAM 3 tracker. |
| [parts/](./parts/README.md) | `SegmenterModule`, `ImageEncoderModule` and `ModelParts`: what the parts of every SAM-family model share. |
| [tracker_export/](./tracker_export/README.md) | `RecordedParts` and `TrackerOnnxSource`: what the exporters of the object and concept trackers share, recording an example run to trace the parts on. |

## Examples

```python
from open_vocabulary_segmentation.backends.sam.models.sam2 import Sam2PromptableSegmenter
```
