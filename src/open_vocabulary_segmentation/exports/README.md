# exports

## Overview

Export of SAM-family graphs to ONNX, as files for ONNX Runtime or as a Triton model repository, and creation of segmenters on the exported graphs. Reached through `export_onnx`, `export_triton` and `build` with `runtime: onnx` or `runtime: triton` of `PromptableSegmenterSettings` and `SegmenterSettings`, so importing the package loads neither `transformers`, ONNX Runtime nor `tritonclient`. SAM, SAM 2, the SAM 3 tracker and EdgeTAM are exported as three graphs: the image encoder with a dynamic batch size, and the one-mask and three-mask decoders with dynamic prompt and token counts; box-prompted segmenters run the export of their promptable segmenter. SAM 3 concept segmentation is exported as four graphs: the vision and text encoders with dynamic batch and text counts, the geometry encoder of one image with a dynamic box count, and the detector with dynamic image and token counts, all traced with eager attention. In a Triton repository, graphs whose first axis is not a batch of requests get `max_batch_size` 0 (`ExportTargets`). Florence-2 generates text and is not exported.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `PromptableSegmenterOnnxExporter`, which traces the image encoder and decoder graphs of a checkpoint and saves them with the processor and manifest. |
| [loader.py](./loader.py) | `PromptableExportLoader`, which creates the segmenter of an export directory on graphs of ONNX Runtime or Triton. |
| [manifest.py](./manifest.py) | `PromptableExportManifest`, the backend, runtime and graph names of an export. |
| [concept_exporter.py](./concept_exporter.py) | `Sam3ConceptOnnxExporter`, which traces the four graphs of a SAM 3 checkpoint and saves them with the processor and manifest. |
| [concept_loader.py](./concept_loader.py) | `ConceptExportLoader`, which creates the SAM 3 concept segmenter of an export directory. |
| [concept_manifest.py](./concept_manifest.py) | `ConceptExportManifest`, the runtime and graph names of a SAM 3 concept export. |
| [export_targets.py](./export_targets.py) | `ExportTargets`, the targets of batched and unbatched graphs as ONNX files or Triton models. |

## Examples

```python
settings.export_onnx(Path("exports/sam2"))
segmenter = dataclasses.replace(settings, weights_path="exports/sam2", runtime=RuntimeKind.ONNX).build()

settings.export_triton(Path("exports/sam2_triton"), "sam2")  # serve exports/sam2_triton/model_repository
segmenter = dataclasses.replace(
    settings, weights_path="exports/sam2_triton", runtime=RuntimeKind.TRITON, triton_url="localhost:8000"
).build()
```
