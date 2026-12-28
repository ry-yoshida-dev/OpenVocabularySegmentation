# models

## Overview

The models of the SAM family. SAM 3's promptable segmenter and EdgeTAM are SAM 2's with another model loaded.

## Components

| Component | Description |
| --------- | ----------- |
| [sam1/](./sam1/README.md) | SAM promptable segmenter. |
| [sam2/](./sam2/README.md) | SAM 2 / SAM 2.1 promptable segmenter. |
| [sam3/](./sam3/README.md) | SAM 3 concept segmentation (text, reference images, exemplars, semantics), promptable tracker and video concept tracker. |
| [edgetam/](./edgetam/README.md) | EdgeTAM promptable segmenter, reusing the SAM 2 implementation. |

## Examples

```python
from open_vocabulary_segmentation.backends.sam.models.sam1 import SamPromptableSegmenter
```
