# sam3

## Overview

Every capability of SAM 3 in `transformers`, from one checkpoint (`facebook/sam3`, gated on the Hugging Face Hub,
`model_type` `sam3_video`):

- **Concept segmentation** (`Sam3Segmenter`, `Sam3Model`): every instance of a text or visual query. A visual query
  reads the text `"visual"` followed by the geometry tokens of its reference boxes, encoded on each reference image
  by the SAM 3 geometry encoder (`PromptEncoder`). Concepts can be refined by positive and negative box exemplars
  drawn on the image, or defined by boxes alone (the text `"visual"`). The
  semantic head gives a probability map per class (`segment_semantic_images`). The model runs as four graphs
  (vision, text, geometry, detector; [graphs/](./graphs/README.md)) whose outputs equal `Sam3Model.forward`. Images
  of a mini-batch are encoded once, text queries once per prompt, and the detector runs once per query over the
  images without exemplars of its class and once over those with exemplars; the exemplars of each image are encoded
  on it and the prompt rows padded to the longest with masked-out tokens. An instance scores its query match times
  the presence of the concept; masks are binarized at `MASK_THRESHOLD` (0.5). `sam3_lite_text` checkpoints load
  through `Sam3LiteTextModel`.
- **Promptable segmentation** (`Sam3PromptableSegmenter`, `Sam3TrackerModel`): points, boxes and masks, like SAM 2,
  at 1008x1008 with 288x288 mask logits.
- **Video concept tracking** (`Sam3ConceptTracker`, `Sam3VideoModel`): detection and tracking of every instance of
  the text and visual queries with stable track ids and per-frame tracker scores; each query is registered with
  its encoded features under its own prompt key. A backward pass starts on its start frame,
  although `transformers` starts one frame earlier. Streams drop lost tracks and free the per-frame fusion records,
  since SAM 3 removes no track of a stream. The vision encoder, the detector and the heavy modules of the tracker
  run as graphs ([graphs/](./graphs/README.md)), tracking exactly as the video model alone; with ONNX Runtime or
  Triton, the model is rebuilt from an export without the weights of its graphs. Mask post-processing
  (hole filling, NMS) needs the optional `kernels` package.

Video object tracking with the SAM 3 tracker is in [memory_tracker/](../memory_tracker/README.md).
`facebook/sam3.1` ships only the original `.pt` weights, which `transformers` cannot load.

## Components

| Component | Description |
| --------- | ----------- |
| [segmenter.py](./segmenter.py) | `Sam3Segmenter`: text, visual, exemplar and visual-only concepts on the graphs of its towers; instances and semantic probabilities; loads the graph modules of a checkpoint. |
| [graphs/](./graphs/README.md) | The four graphs of concept segmentation and the graphs of video concept tracking, their PyTorch modules and towers. |
| [concept_export/](./concept_export/README.md) | Export of concept segmentation to ONNX Runtime and Triton, and loading of the exports. |
| [concept_tracker_export/](./concept_tracker_export/README.md) | Export of video concept tracking to ONNX Runtime and Triton, and loading of the exports. |
| [promptable.py](./promptable.py) | `Sam3PromptableSegmenter`: interactive segmentation with the SAM 3 tracker, the SAM 2 segmenter with its own model and processor. |
| [concept_tracker.py](./concept_tracker.py) | `Sam3ConceptTracker`: loads SAM 3 video from a checkpoint or an export, runs it on the graphs of its towers, applies parameter overrides and opens sessions. |
| [concept_tracking_session.py](./concept_tracking_session.py) | `Sam3ConceptTrackingSession`: propagation, streaming, reset, track removal and frame results. |
| [fusion_state_pruner.py](./fusion_state_pruner.py) | `FusionStatePruner`: frees the per-frame and per-track fusion records of a stream. |
| [prompt_encoder.py](./prompt_encoder.py) | `PromptEncoder`: encodes images, text and visual queries, and the geometry of boxes on an image, caching the geometry of reference images. |
| [prompt_encoding.py](./prompt_encoding.py) | `PromptEncoding`: prompt features of every query of a prompt, reused across image batches; pads prompt rows to the longest. |
| [reference_geometry.py](./reference_geometry.py) | `ReferenceGeometry`: geometry tokens of boxes encoded on their image, a reference image or a segmented one. |
| [query_group.py](./query_group.py) | `QueryGroup`: images decoded together for one query, with or without exemplars. |
| [exemplar_tensors.py](./exemplar_tensors.py) | `ExemplarTensors`: exemplar boxes of a group normalized to CXCYWH, labeled and padded. |
| [prediction.py](./prediction.py) | `Sam3Prediction`: instances and semantic probabilities accumulated query by query. |
| [model_outputs.py](./model_outputs.py) | Type aliases of the detectors `Sam3Model` and `Sam3LiteTextModel` and of their vision and segmentation outputs. |
