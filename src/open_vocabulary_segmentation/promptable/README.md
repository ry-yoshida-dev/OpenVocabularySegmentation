# promptable

## Overview

Promptable visual segmentation: segment the single object each `ObjectPrompt` marks. Backends are SAM, SAM 2, EdgeTAM,
the SAM 3 tracker (points, boxes, masks) and Florence-2 (boxes), selected by `PromptableSegmenterSettings`.

An image is encoded once (`encode`) and prompted any number of times, which makes click-by-click refinement
interactive; `segment` also takes raw images. `MaskOutput` picks the decoder head: the best of three masks for
ambiguous single points (default), always one, always the best of three, or all three candidates. Every mask comes
with the predicted IoU, a stability score and the low-resolution logits that refine it in the next step. Florence-2
writes one mask per box, without scores or logits, and refuses the best of three and the candidates.

The SAM families also find an object shown once on a reference image in other images, training-free (PerSAM):
`learn_appearance` turns a reference mask into an `ObjectAppearance`, and `locate` turns it into a prompt on another
image, with positive and negative points at the most and least similar pixels and the appearance guiding the decoder.

## Components

| Component | Description |
| --------- | ----------- |
| [segmenter.py](./segmenter.py) | `PromptableSegmenter`: runtime-independent base with `encode`, `segment`, `learn_appearance`, `locate`, mini-batching and prompt validation; encodings, mask logits and appearances record the name of the source checkpoint (`weights_name`), so those of an export and of its checkpoint mix. |
| [settings.py](./settings.py) | `PromptableSegmenterSettings`: backend, weights, prompts decoded per pass and how the model runs (`execution`). |
| [loader.py](./loader.py) | `PromptableSegmenterLoader`: loads the segmenter of the settings from a checkpoint or an export directory. |
| [mask_output.py](./mask_output.py) | `MaskOutput`: which masks of the decoder a prompt gives. |
| [encoded_image.py](./encoded_image.py) | `EncodedImage`: image embedding reusable for any number of prompts of the same segmenter. |
| [model_input_placement.py](./model_input_placement.py) | `ModelInputPlacement`: placement of the image in the square model input; maps points, boxes and binary masks (as logits or grid coverage) into it. |
| [input.py](./input.py) | `PromptableInput`: type alias of a raw image or an `EncodedImage`. |

## Examples

```python
segmenter = PromptableSegmenterLoader.load(
    PromptableSegmenterSettings(backend=PromptableBackend.SAM2, weights=WeightsSettings(name="sam2.1-hiera-tiny"))
)
encoding = segmenter.encode(image)
result = segmenter.segment(encoding, [ObjectPrompt.from_coordinates(positive_points=[(420, 310)])])
candidates = segmenter.segment(encoding, [prompt], MaskOutput.ALL_CANDIDATES)
refined = segmenter.segment(encoding, [result[0].refine(negative_points=extra_clicks)])

appearance = segmenter.learn_appearance(reference_image, BinaryImage(value=reference_mask))
target = segmenter.encode(other_image)
found = segmenter.segment(target, segmenter.locate(target, [appearance]))
found = segmenter.segment(target, [found[0].refine()])
```
