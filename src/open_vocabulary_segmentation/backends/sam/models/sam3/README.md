# sam3

## Overview

Every capability of SAM 3 in `transformers`, from one checkpoint (`facebook/sam3`, gated on the Hugging Face Hub,
`model_type` `sam3_video`):

- **Concept segmentation** (`Sam3Segmenter`, `Sam3Model`): every instance of a text or visual query. A visual query
  reads the text `"visual"` followed by the geometry tokens of its reference boxes, encoded on each reference image
  by the SAM 3 geometry encoder (`PromptEncoder`). Concepts can be refined by positive and negative box exemplars
  drawn on the image, or defined by boxes alone (the text `"visual"`). The
  semantic head gives a probability map per class (`segment_semantic_images`). The model runs as four parts
  (vision, text, geometry, detector; [parts/](./parts/README.md)). As in Meta's code, every prompt ends with the CLS
  token the geometry encoder gives the segmented image, which `Sam3Model.forward` leaves out of prompts without
  boxes. Images of a mini-batch are encoded once, text queries once per prompt, and the detector runs once per query
  over the images without exemplars of its class and once over those with exemplars; the exemplars of each image are encoded
  on it and the prompt rows padded to the longest with masked-out tokens. An instance scores its query match times
  the presence of the concept; masks are binarized at `MASK_THRESHOLD` (0.5). `sam3_lite_text` checkpoints load
  through `Sam3LiteTextModel`.
- **Promptable segmentation** (`Sam3PromptableSegmenter`, `Sam3TrackerModel`): points, boxes and masks, like SAM 2,
  at 1008x1008 with 288x288 mask logits.
- **Video concept tracking** (`Sam3ConceptTracker`, `Sam3VideoModel`): detection and tracking of every instance of
  the text and visual queries with stable track ids and per-frame tracker scores; each query is registered with
  its encoded features under its own prompt key, and read with the CLS token of each frame. A backward pass starts
  on its start frame, although `transformers` starts one frame earlier. Streams drop lost tracks and free the
  per-frame fusion records, since SAM 3 removes no track of a stream. The vision encoder, the detector and the heavy
  modules of the tracker run as parts ([parts/](./parts/README.md)), tracking as the video model alone but for that
  token; with ONNX Runtime or Triton, the model is rebuilt from an export without the weights of its parts. Mask
  post-processing (hole filling, NMS) needs the optional `kernels` package.

Video object tracking with the SAM 3 tracker is in [memory_tracker/](../../memory_tracker/README.md).
SAM 3.1 (`facebook/sam3.1`) segments concepts and prompted objects with the same classes, its weights read from Meta's
own checkpoint file ([multiplex_checkpoint/](./multiplex_checkpoint/README.md)), and tracks prompted objects through a
video with a tracker of its own ([multiplex_tracker/](./multiplex_tracker/README.md)), which needs the `sam31-tracking`
extra; concept tracking refuses it.

## Components

| Component | Description |
| --------- | ----------- |
| [weights.py](./weights.py) | `SAM3_WEIGHTS`: empty, since `license_kit` does not have the SAM License; every SAM 3 checkpoint counts as undeclared unless the settings give its license. |
| [segmenter.py](./segmenter.py) | `Sam3Segmenter`: text, visual, exemplar and visual-only concepts on its parts; instances and semantic probabilities; loads the part modules of a checkpoint. |
| [parts/](./parts/README.md) | The four parts of concept segmentation and the parts of video concept tracking. |
| [multiplex_checkpoint/](./multiplex_checkpoint/README.md) | Loading of SAM 3.1 from Meta's checkpoint file into the models of `transformers`. |
| [multiplex_tracker/](./multiplex_tracker/README.md) | Video object tracking with SAM 3.1 by the `sam31-tracker` package (`sam31-tracking` extra). |
| [concept_export/](./concept_export/README.md) | Export of concept segmentation to ONNX Runtime and Triton, and loading of the exports. |
| [concept_tracker_export/](./concept_tracker_export/README.md) | Export of video concept tracking to ONNX Runtime and Triton, and loading of the exports. |
| [promptable.py](./promptable.py) | `Sam3PromptableSegmenter`: interactive segmentation with the SAM 3 tracker, the SAM 2 segmenter with its own model and processor. |
| [concept_tracker.py](./concept_tracker.py) | `Sam3ConceptTracker`: loads SAM 3 video from a checkpoint, runs it on its parts, applies parameter overrides and opens sessions. |
| [concept_tracking_session.py](./concept_tracking_session.py) | `Sam3ConceptTrackingSession`: propagation, streaming, reset, track removal and frame results. |
| [fusion_state_pruner.py](./fusion_state_pruner.py) | `FusionStatePruner`: frees the per-frame and per-track fusion records of a stream. |
| [prompt_encoder.py](./prompt_encoder.py) | `PromptEncoder`: encodes images, text and visual queries, and the geometry of boxes on an image, caching the geometry of reference images. |
| [prompt_encoding.py](./prompt_encoding.py) | `PromptEncoding`: prompt features of every query of a prompt, reused across image batches; pads prompt rows to the longest. |
| [prompt_tokens.py](./prompt_tokens.py) | `PromptTokens`: tokens of the detector prompt with their attention mask: a text, the boxes of one image, or parts joined into one prompt row. |
| [prediction_accumulator.py](./prediction_accumulator.py) | `Sam3PredictionAccumulator`: instances and semantic probabilities accumulated query by query. |
| [model_outputs.py](./model_outputs.py) | Type aliases of the detectors `Sam3Model` and `Sam3LiteTextModel`, of their geometry encoders and of their vision and segmentation outputs. |
