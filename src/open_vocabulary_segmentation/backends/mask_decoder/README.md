# mask_decoder

## Overview

Shared implementation of SAM-family promptable segmenters (SAM, SAM 2, SAM 3 tracker, EdgeTAM): an image encoder run once per
image, and a prompt encoder plus mask decoder run per prompt pass. `MaskDecoderSegmenter` groups the prompts of an
image by their elements (points, box, mask, appearance) and point count, so every pass decodes prompts of one shape without padding, in
passes of `decode_batch_size`; prompts with a mask are decoded one at a time, since SAM-family decoders add the dense
mask embedding before repeating the image embedding per prompt. `MaskOutput` selects the one-mask or three-mask head
per group. Logits are upscaled a few masks at a time, binarized at 0 and scored for stability (IoU of the masks at
±1 around the threshold); predicted IoU is clipped to `[0, 1]`.

Appearances follow PerSAM: the main embedding of the reference image is averaged under the reference mask; a prompt
with an appearance biases the decoder's token-to-image attention by the standardized cosine similarity of every
embedding location to it and adds it to the prompt tokens before every decoder layer (`AppearanceGuidance`).

The image encoder and the decoders are parts (`MaskDecoderParts`) run by PyTorch, ONNX Runtime or a Triton server:
the PyTorch modules wrapping the `transformers` model are the parts exported to ONNX. One decoder part per mask head
serves every kind of prompt: `PromptArrays` lays points, box corners and padding tokens out in one sequence as the
model's prompt encoder does (SAM 2, the SAM 3 tracker and EdgeTAM follow every box with a padding token, SAM does not),
and gives a missing mask or appearance as zeros, which `PromptEmbedding` and the decoder treat exactly as absent.

Points, boxes and binary masks are mapped into the model input by `ModelInputPlacement`; a binary mask becomes logits of
±10 at the mask prompt resolution (4x the main embedding side: 256 for SAM and SAM 2, 288 for SAM 3).

## Components

| Component | Description |
| --------- | ----------- |
| [segmenter.py](./segmenter.py) | `MaskDecoderSegmenter`: grouping, passes, head selection, upscaling and stability scores on its parts; `decoder_inputs` builds the inputs of one decoder pass; `class_of` gives the segmenter class of an exported family; subclasses load the part modules and the processor. |
| [parts.py](./parts.py) | `MaskDecoderParts`: the image encoder and the one-mask and three-mask decoder parts, as PyTorch modules or run by any `ModelRuntime`. |
| [export/](./export/README.md) | Export of SAM-family promptable segmenters to ONNX Runtime and Triton, and loading of the exports. |
| [module.py](./module.py) | `MaskDecoderModule`: base of the decoder parts, image features and `PromptArrays` in, `masks` and `iou_scores` out, with dynamic prompt and token counts. |
| [prompt_embedding.py](./prompt_embedding.py) | `PromptEmbedding`: sparse and dense embeddings of a `transformers` prompt encoder computed from `PromptArrays`, identical to the encoder's own for every kind of prompt. |
| [prompt_arrays.py](./prompt_arrays.py) | `PromptArrays`: prompts of the same elements and point count in the model input as the decoder inputs, every input present: one token sequence of points, box corners and padding, a mask with a presence flag, and appearance guidance or zeros. |
| [appearance_guidance.py](./appearance_guidance.py) | `AppearanceGuidance`: similarity of appearances to an image embedding, as attention bias and target embedding. |
| [point_label.py](./point_label.py) | `PointLabel`: positive, negative, not-a-point and box corner labels of the prompt tokens, shared by the segmenters and the video trackers. |
| [decoded_masks.py](./decoded_masks.py) | `DecodedMasks`: logits and predicted IoU of one pass, with best-candidate selection. |
