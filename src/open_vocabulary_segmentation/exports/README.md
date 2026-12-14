# exports

## Overview

Export of SAM-family graphs to ONNX, as files for ONNX Runtime or as a Triton model repository, and creation of segmenters on the exported graphs. Reached through `export_onnx`, `export_triton` and `build` with `runtime: onnx` or `runtime: triton` of `PromptableSegmenterSettings`, `SegmenterSettings`, `ObjectTrackerSettings` and `ConceptTrackerSettings`, so importing the package loads neither `transformers`, ONNX Runtime nor `tritonclient`. SAM, SAM 2, the SAM 3 tracker and EdgeTAM are exported as three graphs: the image encoder with a dynamic batch size, and the one-mask and three-mask decoders with dynamic prompt and token counts; box-prompted segmenters run the export of their promptable segmenter. SAM 3 concept segmentation is exported as four graphs: the vision and text encoders with dynamic batch and text counts, the geometry encoder of one image with a dynamic box count, and the detector with dynamic image and token counts, all traced with eager attention. The SAM 2, SAM 3 and EdgeTAM video trackers are exported as five graphs, the image encoder, the two mask decoder heads, the memory attention and the memory encoder, traced on what they receive while the model tracks two objects through noise frames, with dynamic batch, token, memory frame and pointer counts; the processor, the model configuration and the weights the model keeps are saved with them, so the tracker is rebuilt without the weights of the exported modules. SAM 3 video concept tracking is exported as eight graphs, the concept graphs (its vision graph also running the tracker neck) and the tracker graphs, traced on what they receive while the model tracks a text and a visual query through noise frames with every detection kept; its one-mask head, unused by SAM 3 video, is traced on the inputs of the three-mask head. In a Triton repository, graphs whose first axis is not a batch of requests get `max_batch_size` 0 (`ExportTargets`). Florence-2 generates text and is not exported.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `PromptableSegmenterOnnxExporter`, which traces the image encoder and decoder graphs of a checkpoint and saves them with the processor and manifest. |
| [loader.py](./loader.py) | `PromptableExportLoader`, which creates the segmenter of an export directory on graphs of ONNX Runtime or Triton. |
| [manifest.py](./manifest.py) | `PromptableExportManifest`, the backend, runtime and graph names of an export. |
| [concept_exporter.py](./concept_exporter.py) | `Sam3ConceptOnnxExporter`, which traces the four graphs of a SAM 3 checkpoint and saves them with the processor and manifest. |
| [concept_loader.py](./concept_loader.py) | `ConceptExportLoader`, which creates the SAM 3 concept segmenter of an export directory. |
| [concept_manifest.py](./concept_manifest.py) | `ConceptExportManifest`, the runtime and graph names of a SAM 3 concept export. |
| [concept_tracker_exporter.py](./concept_tracker_exporter.py) | `ConceptTrackerOnnxExporter`, which traces the eight graphs of SAM 3 video concept tracking and saves them with the processor, the rest of the model and the manifest. |
| [concept_tracker_loader.py](./concept_tracker_loader.py) | `ConceptTrackerExportLoader`, which creates the SAM 3 video concept tracker of an export directory. |
| [concept_tracker_manifest.py](./concept_tracker_manifest.py) | `ConceptTrackerExportManifest`, the runtime and graph names of a SAM 3 video concept tracking export. |
| [tracker_exporter.py](./tracker_exporter.py) | `TrackerOnnxExporter`, which traces the five graphs of a video tracker and saves them with the processor, the rest of the model and the manifest. |
| [tracker_loader.py](./tracker_loader.py) | `TrackerExportLoader`, which creates the video tracker of an export directory. |
| [tracker_manifest.py](./tracker_manifest.py) | `TrackerExportManifest`, the runtime and graph names of a video tracker export. |
| [graph_call_recorder.py](./graph_call_recorder.py) | `GraphCallRecorder`, which runs a graph, records its inputs and gives the largest call, repeated along the dynamic axes, to trace it on. |
| [noise_frames.py](./noise_frames.py) | `NoiseFrames`, the reproducible noise frames trackers are exported on. |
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
