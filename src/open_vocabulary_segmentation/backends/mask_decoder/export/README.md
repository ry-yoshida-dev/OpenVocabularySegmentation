# export

## Overview

Export of SAM, SAM 2, the SAM 3 tracker and EdgeTAM to ONNX, as files for ONNX Runtime or as a Triton model repository,
and creation of promptable segmenters on the exported parts. `OnnxExportSettings` of `inference_engine` chooses the
runtime; `PromptableSegmenterLoader` opens an export when `execution.runtime` is `onnx` or `triton`.

Three parts are exported: the image encoder with a dynamic batch size, and the one-mask and three-mask decoders with
dynamic prompt and token counts. In a Triton repository, the decoders get `max_batch_size` 0, since their first axis is
not a batch of requests. Box-prompted segmenters run the export of their promptable segmenter, made from
`SegmenterSettings.promptable_settings()`. Florence-2 generates text and is not exported.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx/](./onnx/README.md) | `PromptableSegmenterOnnxExporter`, which traces the parts of a checkpoint and saves them with the processor and manifest. |
| [loader.py](./loader.py) | `PromptableExportLoader`, which creates the segmenter of an export directory on parts of ONNX Runtime or Triton. |
| [manifest.py](./manifest.py) | `PromptableExportManifest`, the backend, runtime and part names of an export. |

## Examples

```python
PromptableSegmenterOnnxExporter().export(settings, Path("exports/sam2"))
onnx = RuntimeSettings(runtime=RuntimeKind.ONNX)
segmenter = PromptableSegmenterLoader.load(
    dataclasses.replace(settings, weights=WeightsSettings(name="exports/sam2"), execution=onnx)
)

# then serve exports/sam2_triton/model_repository
PromptableSegmenterOnnxExporter().export(
    settings,
    Path("exports/sam2_triton"),
    OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="sam2"),
)
triton = RuntimeSettings(runtime=RuntimeKind.TRITON, triton_url="localhost:8000")
segmenter = PromptableSegmenterLoader.load(
    dataclasses.replace(settings, weights=WeightsSettings(name="exports/sam2_triton"), execution=triton)
)
```
