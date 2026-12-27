# mask_decoder

## Overview

Shared implementation of SAM-family promptable segmenters (SAM, SAM 2, SAM 3 tracker, EdgeTAM): an image encoder run once per
image, and a prompt encoder plus mask decoder run per prompt pass. `MaskDecoderSegmenter` groups the prompts of an
image by `PromptSignature` (point count, box, mask, appearance) so every pass decodes prompts of one shape without padding, in
passes of `decode_batch_size`; prompts with a mask are decoded one at a time, since SAM-family decoders add the dense
mask embedding before repeating the image embedding per prompt. `MaskOutput` selects the one-mask or three-mask head
per group. Logits are upscaled a few masks at a time, binarized at 0 and scored for stability (IoU of the masks at
±1 around the threshold); predicted IoU is clipped to `[0, 1]`.

Appearances follow PerSAM: the main embedding of the reference image is averaged under the reference mask; a prompt
with an appearance biases the decoder's token-to-image attention by the standardized cosine similarity of every
embedding location to it and adds it to the prompt tokens before every decoder layer (`AppearanceGuidance`).

The image encoder and the decoders are graphs (`MaskDecoderTowers`) run by PyTorch, ONNX Runtime or a Triton server:
the PyTorch modules wrapping the `transformers` model are the graphs exported to ONNX. One decoder graph per mask head
serves every prompt signature: `PromptArrays` lays points, box corners and padding tokens out in one sequence as the
model's prompt encoder does (SAM 2, the SAM 3 tracker and EdgeTAM follow every box with a padding token, SAM does not),
and gives a missing mask or appearance as zeros, which `PromptEmbedding` and the decoder treat exactly as absent.

Points, boxes and binary masks are mapped into the model input frame by `ModelFrame`; a binary mask becomes logits of
±10 at the mask prompt resolution (4x the main embedding side: 256 for SAM and SAM 2, 288 for SAM 3).

## Components

| Component | Description |
| --------- | ----------- |
| [segmenter.py](./segmenter.py) | `MaskDecoderSegmenter`: grouping, passes, head selection, upscaling and stability scores on the graphs of its towers; `decoder_inputs` builds the feed of one decoder pass; generic over the processor type; subclasses load the graph modules and the processor. |
| [towers.py](./towers.py) | `MaskDecoderTowers`: the image encoder and the one-mask and three-mask decoder graphs, run by any `GraphRuntime`. |
| [pretrained_processor.py](./pretrained_processor.py) | `PretrainedProcessor`: what the segmenters need of every processor, saving it next to exported graphs. |
| [modules.py](./modules.py) | `MaskDecoderModules`: the PyTorch modules of those graphs, run with PyTorch or exported. |
| [export/](./export/README.md) | Export of SAM-family promptable segmenters to ONNX Runtime and Triton, and loading of the exports. |
| [graph_module.py](./graph_module.py) | `SegmenterGraphModule`: base of the graph modules (also of SAM 3 concept segmentation), naming their inputs, outputs and dynamic axes, and run with PyTorch by `to_graph`. |
| [image_encoder_graph.py](./image_encoder_graph.py) | `ImageEncoderGraph`: base of the image encoder graphs, `pixel_values` in and the image features out. |
| [prompt_graph.py](./prompt_graph.py) | `MaskDecoderGraph`: base of the decoder graphs, image features and `PromptArrays` in, `masks` and `iou_scores` out, with dynamic prompt and token counts. |
| [prompt_embedding.py](./prompt_embedding.py) | `PromptEmbedding`: sparse and dense embeddings of a `transformers` prompt encoder computed from `PromptArrays`, identical to the encoder's own for every signature. |
| [prompt_signature.py](./prompt_signature.py) | `PromptSignature`: shape of a prompt, whether it is ambiguous and batchable. |
| [prompt_arrays.py](./prompt_arrays.py) | `PromptArrays`: prompts of one signature in the model frame as the decoder inputs, every input present: one token sequence of points, box corners and padding, a mask with a presence flag, and appearance guidance or zeros. |
| [appearance_guidance.py](./appearance_guidance.py) | `AppearanceGuidance`: similarity of appearances to an image embedding, as attention bias and target embedding. |
| [point_label.py](./point_label.py) | `PointLabel`: positive, negative, not-a-point and box corner labels of the prompt tokens, shared by the segmenters and the video trackers. |
| [decoded_masks.py](./decoded_masks.py) | `DecodedMasks`: logits and predicted IoU of one pass, with best-candidate selection. |
| [preprocessed_images.py](./preprocessed_images.py) | `PreprocessedImages`: pixel values and frames of a mini-batch. |
| [prediction.py](./prediction.py) | `PromptMask`: one decoded mask before the masks of an image are assembled. |
