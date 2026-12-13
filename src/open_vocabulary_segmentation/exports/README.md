# exports

## Overview

Export of SAM-family graphs to ONNX, as files for ONNX Runtime or as a Triton model repository, and creation of promptable segmenters on the exported graphs. Reached through `PromptableSegmenterSettings.export_onnx`, `PromptableSegmenterSettings.export_triton` and `PromptableSegmenterSettings.build` with `runtime: onnx` or `runtime: triton`, so importing the package loads neither `transformers`, ONNX Runtime nor `tritonclient`. SAM, SAM 2, the SAM 3 tracker and EdgeTAM are exported as three graphs: the image encoder with a dynamic batch size, and the one-mask and three-mask decoders with dynamic prompt and token counts. Florence-2 generates text and is not exported.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `PromptableSegmenterOnnxExporter`, which traces the image encoder and decoder graphs of a checkpoint and saves them with the processor and manifest. |
| [loader.py](./loader.py) | `PromptableExportLoader`, which creates the segmenter of an export directory on graphs of ONNX Runtime or Triton. |
| [manifest.py](./manifest.py) | `PromptableExportManifest`, the backend, runtime and graph names of an export. |

## Examples

```python
settings.export_onnx(Path("exports/sam2"))
segmenter = dataclasses.replace(settings, weights_path="exports/sam2", runtime=RuntimeKind.ONNX).build()

settings.export_triton(Path("exports/sam2_triton"), "sam2")  # serve exports/sam2_triton/model_repository
segmenter = dataclasses.replace(
    settings, weights_path="exports/sam2_triton", runtime=RuntimeKind.TRITON, triton_url="localhost:8000"
).build()
```
