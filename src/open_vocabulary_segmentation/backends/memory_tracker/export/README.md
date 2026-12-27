# export

## Overview

Export of the SAM 2, SAM 3 and EdgeTAM video trackers to ONNX, as files for ONNX Runtime or as a Triton model
repository, and creation of trackers on the exported graphs. `OnnxExportSettings` of `inference_engine` chooses the
runtime; `ObjectTrackerSettings.build` with `execution.runtime` `onnx` or `triton` opens an export.

Five graphs are exported: the image encoder, the two mask decoder heads, the memory attention and the memory encoder.
They are traced on what they receive while the model tracks two objects through noise frames
([tracker_export/](../../tracker_export/README.md)), with dynamic batch, token, memory frame and pointer counts. The
processor, the model configuration and the weights the model keeps are saved with them, so the tracker is rebuilt
without the weights of the exported modules.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `TrackerOnnxExporter`, which traces the graphs of a video tracker and saves them with the processor, the rest of the model and the manifest. |
| [source.py](./source.py) | `TrackerExportSource`, the recorded graphs, processor, rest of the model and manifest of a tracker as `OnnxCheckpointExporter` of `inference_engine` exports them. |
| [loader.py](./loader.py) | `TrackerExportLoader`, which creates the video tracker of an export directory. |
| [manifest.py](./manifest.py) | `TrackerExportManifest`, the runtime and graph names of an export. |

## Examples

```python
TrackerOnnxExporter().export(settings, Path("exports/sam2_tracker"))
tracker = dataclasses.replace(
    settings,
    weights_path="exports/sam2_tracker",
    execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX),
).build()
```
