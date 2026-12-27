# concept_tracker_export

## Overview

Export of SAM 3 video concept tracking to ONNX, as files for ONNX Runtime or as a Triton model repository, and creation
of `Sam3ConceptTracker` on the exported parts. `OnnxExportSettings` of `inference_engine` chooses the runtime;
`ConceptTrackerLoader` opens an export when `execution.runtime` is `onnx` or `triton`.

Eight parts are exported: the concept parts, whose vision part also runs the tracker neck, and the tracker parts.
They are traced on what they receive while the model tracks a text and a visual query through noise frames with every
detection kept ([tracker_export/](../../tracker_export/README.md)); the one-mask head, unused by SAM 3 video, is traced
on the inputs of the three-mask head. The processor, the model configuration and the weights the model keeps are saved
with them, so the tracker is rebuilt without the weights of the exported modules.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx/](./onnx/README.md) | `ConceptTrackerOnnxExporter`, which traces the parts of SAM 3 video and saves them with the processor, the rest of the model and the manifest. |
| [loader.py](./loader.py) | `ConceptTrackerExportLoader`, which rebuilds the model of an export directory and creates its concept tracker. |
| [manifest.py](./manifest.py) | `ConceptTrackerExportManifest`, the runtime and part names of an export. |

## Examples

```python
ConceptTrackerOnnxExporter().export(settings, Path("exports/sam3_video"))
onnx = RuntimeSettings(runtime=RuntimeKind.ONNX)
tracker = ConceptTrackerLoader.load(
    dataclasses.replace(settings, weights=WeightsSettings(name="exports/sam3_video"), execution=onnx)
)
```
