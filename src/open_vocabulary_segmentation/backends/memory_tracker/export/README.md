# export

## Overview

Export of the SAM 2, SAM 3 and EdgeTAM video trackers to ONNX, as files for ONNX Runtime or as a Triton model
repository, and creation of trackers on the exported parts. `OnnxExportSettings` of `inference_engine` chooses the
runtime; `ObjectTrackerLoader` opens an export when `execution.runtime` is `onnx` or `triton`.

Five parts are exported: the image encoder, the two mask decoder heads, the memory attention and the memory encoder.
They are traced on what they receive while the model tracks two objects through noise frames
([tracker_export/](../../tracker_export/README.md)), with dynamic batch, token, memory frame and pointer counts. The
processor, the model configuration and the weights the model keeps are saved with them, so the tracker is rebuilt
without the weights of the exported modules.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx/](./onnx/README.md) | `ObjectTrackerOnnxExporter`, which traces the parts of a video tracker and saves them with the processor, the rest of the model and the manifest. |
| [loader.py](./loader.py) | `ObjectTrackerExportLoader`, which rebuilds the model of an export directory and creates its video tracker. |
| [manifest.py](./manifest.py) | `ObjectTrackerExportManifest`, the runtime and part names of an export. |

## Examples

```python
ObjectTrackerOnnxExporter().export(settings, Path("exports/sam2_tracker"))
onnx = RuntimeSettings(runtime=RuntimeKind.ONNX)
tracker = ObjectTrackerLoader.load(
    dataclasses.replace(settings, weights=WeightsSettings(name="exports/sam2_tracker"), execution=onnx)
)
```
