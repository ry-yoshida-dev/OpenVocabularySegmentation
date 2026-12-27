# concept_tracker_export

## Overview

Export of SAM 3 video concept tracking to ONNX, as files for ONNX Runtime or as a Triton model repository, and creation
of `Sam3ConceptTracker` on the exported graphs. `OnnxExportSettings` of `inference_engine` chooses the runtime;
`ConceptTrackerSettings.build` with `execution.runtime` `onnx` or `triton` opens an export.

Eight graphs are exported: the concept graphs, whose vision graph also runs the tracker neck, and the tracker graphs.
They are traced on what they receive while the model tracks a text and a visual query through noise frames with every
detection kept ([tracker_export/](../../tracker_export/README.md)); the one-mask head, unused by SAM 3 video, is traced
on the inputs of the three-mask head. The processor, the model configuration and the weights the model keeps are saved
with them, so the tracker is rebuilt without the weights of the exported modules.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `ConceptTrackerOnnxExporter`, which traces the graphs of SAM 3 video and saves them with the processor, the rest of the model and the manifest. |
| [source.py](./source.py) | `ConceptTrackerExportSource`, the recorded graphs, processor, rest of the model and manifest of SAM 3 video as `OnnxCheckpointExporter` of `inference_engine` exports them. |
| [loader.py](./loader.py) | `ConceptTrackerExportLoader`, which creates the concept tracker of an export directory. |
| [manifest.py](./manifest.py) | `ConceptTrackerExportManifest`, the runtime and graph names of an export. |

## Examples

```python
ConceptTrackerOnnxExporter().export(settings, Path("exports/sam3_video"))
tracker = dataclasses.replace(
    settings,
    weights_path="exports/sam3_video",
    execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX),
).build()
```
