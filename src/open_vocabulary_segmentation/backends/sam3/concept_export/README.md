# concept_export

## Overview

Export of SAM 3 concept segmentation to ONNX, as files for ONNX Runtime or as a Triton model repository, and creation
of `Sam3Segmenter` on the exported parts. `OnnxExportSettings` of `inference_engine` chooses the runtime;
`SegmenterLoader` opens an export when `execution.runtime` is `onnx` or `triton`.

Four parts are exported, all traced with eager attention: the vision and text encoders with dynamic batch and text
counts, the geometry encoder of one image with a dynamic box count, and the detector with dynamic image and token
counts. In a Triton repository, the geometry encoder and the detector get `max_batch_size` 0, since their first axis is
not a batch of requests.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx/](./onnx/README.md) | `Sam3ConceptOnnxExporter`, which traces the parts of a SAM 3 checkpoint and saves them with the processor and manifest. |
| [loader.py](./loader.py) | `ConceptExportLoader`, which creates the concept segmenter of an export directory. |
| [manifest.py](./manifest.py) | `ConceptExportManifest`, the runtime and part names of an export. |

## Examples

```python
Sam3ConceptOnnxExporter().export(settings, Path("exports/sam3"))
onnx = RuntimeSettings(runtime=RuntimeKind.ONNX)
segmenter = SegmenterLoader.load(
    dataclasses.replace(settings, weights=WeightsSettings(name="exports/sam3"), execution=onnx)
)
```
