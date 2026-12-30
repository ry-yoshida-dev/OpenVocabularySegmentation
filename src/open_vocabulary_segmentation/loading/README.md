# loading

## Overview

Loads the segmenters from their settings, and the checkpoints of `transformers` models the segmenters and trackers run.

## Components

| Component | Description |
| --------- | ----------- |
| [segmenter.py](./segmenter.py) | `load_segmenter`: loads the segmenter of `SegmenterSettings`, importing its backend only and refusing settings the backend cannot run before anything is downloaded. |
| [promptable_segmenter.py](./promptable_segmenter.py) | `load_promptable_segmenter`: loads the segmenter of `PromptableSegmenterSettings` from a checkpoint or an export directory. |
| [checkpoint.py](./checkpoint.py) | `Checkpoint`: a checkpoint or export directory whose use has been checked, with its license; checks its `model_type` and loads its model and processor, or a file of pickled tensors once it is scanned. |

## Examples

```python
segmenter = load_segmenter(settings)

checkpoint = Checkpoint.locate(SAM2_WEIGHTS, WeightsSettings(name="sam2.1-hiera-tiny"), model_downloader)
checkpoint.require_model_type(PromptableBackend.SAM2.model_types)
```
