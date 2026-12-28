# preprocessing

## Overview

What is done with images before a model reads them: images are cut into overlapping crops with a grid of points on each
for automatic mask generation, prompts are mapped into the input of a promptable segmenter, and the frames of a video
are converted to RGB for the trackers.

## Components

| Component | Description |
| --------- | ----------- |
| [crop_box.py](./crop_box.py) | `CropBox`: crop layout of every layer, point grids and detection of masks cut by a crop. |
| [image_crop.py](./image_crop.py) | `ImageCrop`: RGB pixels of a crop with the image they come from; cuts images one at a time. |
| [model_input_placement.py](./model_input_placement.py) | `ModelInputPlacement`: placement of the image in the square model input; maps points, boxes and binary masks (as logits or grid coverage) into it. |
| [video_frame_converter.py](./video_frame_converter.py) | `VideoFrameConverter`: converts the frames of a whole video to RGB, checks that they share one size and stacks them for a video processor. |

## Examples

```python
for crop in ImageCrop.iterate(images, layer_count=1, overlap_ratio=0.34):
    print(crop.image_index, crop.box.xyxy, crop.box.point_grid(points_per_side=32).shape)
```
