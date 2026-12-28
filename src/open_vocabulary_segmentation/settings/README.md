# settings

## Overview

What the loaders of the image segmenters read, buildable from the YAML presets in [config/](../config/README.md).

## Components

| Component | Description |
| --------- | ----------- |
| [segmenter.py](./segmenter.py) | `SegmenterSettings`: backend, weights, thresholds, box detector and how the model runs (`execution`); `promptable_settings()` gives the settings of the promptable segmenter of a box-prompted backend. |
| [promptable_segmenter.py](./promptable_segmenter.py) | `PromptableSegmenterSettings`: backend, weights, prompts decoded per pass and how the model runs (`execution`). |

## Examples

```python
settings = PromptableSegmenterSettings(
    backend=PromptableBackend.SAM2, weights=WeightsSettings(name="sam2.1-hiera-tiny")
)
```
