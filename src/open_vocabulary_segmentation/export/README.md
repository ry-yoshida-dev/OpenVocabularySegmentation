# export

## Overview

What the exports of every segmenter and tracker share. The export of each model is with the model, under
[backends/](../backends/README.md).

## Components

| Component | Description |
| --------- | ----------- |
| [models.py](./models.py) | `ExportedSegmenterModels`: what an export directory records of its models; checks that they were exported for the runtime of the settings and opens them. |

## Examples

```python
exported_models = ExportedPromptableModels.read(directory)
models = exported_models.open_models(execution, directory)  # by role, such as "image_encoder"
```
