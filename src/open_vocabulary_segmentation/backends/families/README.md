# families

## Overview

The Enums naming the model families the settings choose from. They import nothing of a family until it is asked for.

## Components

| Component | Description |
| --------- | ----------- |
| [segmenter.py](./segmenter.py) | `SegmenterBackend`: open-vocabulary segmentation backends, whether they need a box detector and whether they are exported. |
| [promptable.py](./promptable.py) | `PromptableBackend`: promptable segmentation backends, the prompt elements each takes, its checkpoints, the catalog of those declared, and its segmenter class. |
| [object_tracker.py](./object_tracker.py) | `ObjectTrackerBackend`: object tracking backends, their checkpoints and the catalog of those declared. |

## Examples

```python
PromptableBackend.SAM2.supported_prompt_elements
SegmenterBackend.SAM2.is_box_prompted  # True: masks the boxes of a detector
```
