# export

## Overview

Export of SAM, SAM 2, the SAM 3 tracker and EdgeTAM to ONNX, as files for ONNX Runtime or as a Triton model repository,
and creation of promptable segmenters on the exported graphs. `OnnxExportSettings` of `inference_engine` chooses the
runtime; `PromptableSegmenterSettings.build` with `execution.runtime` `onnx` or `triton` opens an export.

Three graphs are exported: the image encoder with a dynamic batch size, and the one-mask and three-mask decoders with
dynamic prompt and token counts. In a Triton repository, the decoders get `max_batch_size` 0, since their first axis is
not a batch of requests. Box-prompted segmenters run the export of their promptable segmenter, made from
`SegmenterSettings.promptable_settings()`. Florence-2 generates text and is not exported.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `PromptableSegmenterOnnxExporter`, which traces the graphs of a checkpoint and saves them with the processor and manifest. |
| [source.py](./source.py) | `PromptableExportSource`, the graphs, processor and manifest of a checkpoint as `OnnxCheckpointExporter` of `inference_engine` exports them. |
| [loader.py](./loader.py) | `PromptableExportLoader`, which creates the segmenter of an export directory on graphs of ONNX Runtime or Triton. |
| [manifest.py](./manifest.py) | `PromptableExportManifest`, the backend, runtime and graph names of an export. |

## Examples

```python
PromptableSegmenterOnnxExporter().export(settings, Path("exports/sam2"))
segmenter = dataclasses.replace(
    settings, weights_path="exports/sam2", execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX)
).build()

# then serve exports/sam2_triton/model_repository
PromptableSegmenterOnnxExporter().export(
    settings,
    Path("exports/sam2_triton"),
    OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="sam2"),
)
segmenter = dataclasses.replace(
    settings,
    weights_path="exports/sam2_triton",
    execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.TRITON, triton_url="localhost:8000"),
).build()
```
