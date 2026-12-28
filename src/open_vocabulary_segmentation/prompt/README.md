# prompt

## Overview

What a model is asked to segment, besides the text and visual queries of `Prompt` in `open_vocabulary_detector`.

| Prompt | Marks | Read by |
| ------ | ----- | ------- |
| `ObjectPrompt` | One object, by points on and off it, a box, a mask or a learned appearance | `PromptableSegmenter`, `ObjectTracker` |
| `ImageExemplars` | Every instance of a class, by boxes around examples and look-alikes on the same image | SAM 3 `OpenVocabularySegmenter` |

Something must mark the object of an `ObjectPrompt`: positive points, a box or a mask. The mask is either a
`BinaryImage` of the image or the `MaskLogits` of a previous prediction, which is how SAM refines a mask click by click.
An `ObjectAppearance` guides the decoder of the SAM image segmenters towards an object seen on a reference image
(PerSAM) without marking a location itself. Exemplars refine the text queries of their class, or replace them with
`is_text_ignored`.

Prompts are validated against the image and the model before inference.

## Components

| Component | Description |
| --------- | ----------- |
| [object.py](./object.py) | `ObjectPrompt`: points, box, mask and appearance of one object; plain-coordinate constructor, added clicks, validation. |
| [element.py](./element.py) | `PromptElement`: point, box, mask and appearance, the elements an `ObjectPrompt` may hold and a backend may take. |
| [mask.py](./mask.py) | `MaskPrompt`: type alias of `MaskLogits` and `BinaryImage`. |
| [mask_logits.py](./mask_logits.py) | `MaskLogits`: low-resolution logits of a prediction, tied to its checkpoint and image size. |
| [mask_output.py](./mask_output.py) | `MaskOutput`: which masks of the decoder an `ObjectPrompt` gives. |
| [appearance.py](./appearance.py) | `ObjectAppearance`: mean image embedding of an object on a reference image, tied to its checkpoint. |
| [box_exemplars.py](./box_exemplars.py) | `BoxExemplars`: positive and negative `Boxes2D` of one class, optionally replacing its text. |
| [image_exemplars.py](./image_exemplars.py) | `ImageExemplars`: box exemplars of one image keyed by class name, validated against the prompt and image. |

## Examples

```python
prompt = ObjectPrompt.from_coordinates(positive_points=[(420, 310)], negative_points=[(600, 300)])
result = promptable_segmenter.segment(image, [prompt])
next_prompt = result[0].refine(negative_points=Points2D(value=np.array([[380.0, 290.0]])))

exemplars = ImageExemplars({"car": BoxExemplars(positive_boxes=boxes_of_taxis, negative_boxes=boxes_of_police_cars)})
taxis = sam3.segment(image, Prompt.from_texts({"car": ("taxi",)}), exemplars)
```
