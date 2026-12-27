# concept_export

## Overview

Export of SAM 3 concept segmentation to ONNX, as files for ONNX Runtime or as a Triton model repository, and creation
of `Sam3Segmenter` on the exported graphs. `OnnxExportSettings` of `inference_engine` chooses the runtime;
`SegmenterSettings.build` with `execution.runtime` `onnx` or `triton` opens an export.

Four graphs are exported, all traced with eager attention: the vision and text encoders with dynamic batch and text
counts, the geometry encoder of one image with a dynamic box count, and the detector with dynamic image and token
counts. In a Triton repository, the geometry encoder and the detector get `max_batch_size` 0, since their first axis is
not a batch of requests.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `Sam3ConceptOnnxExporter`, which traces the graphs of a SAM 3 checkpoint and saves them with the processor and manifest. |
| [source.py](./source.py) | `ConceptExportSource`, the graphs, processor and manifest of a checkpoint as `OnnxCheckpointExporter` of `inference_engine` exports them. |
| [loader.py](./loader.py) | `ConceptExportLoader`, which creates the concept segmenter of an export directory. |
| [manifest.py](./manifest.py) | `ConceptExportManifest`, the runtime and graph names of an export. |

## Examples

```python
Sam3ConceptOnnxExporter().export(settings, Path("exports/sam3"))
segmenter = dataclasses.replace(
    settings, weights_path="exports/sam3", execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX)
).build()
```
