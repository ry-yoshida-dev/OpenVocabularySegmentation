# image

## Overview

Images accepted by every segmenter, mask generator and tracker: PIL images of any mode or
[ImageContainer](https://github.com/ry-yoshida-dev/ImageContainer) containers of any channel order (array, PIL,
tensor; RGB, BGR, gray ...). Models read RGB PIL images; transparent pixels are composited over
white, and 16-bit, 32-bit and float grayscale images are stretched from their minimum to their maximum onto 8 bits.

## Components

| Component | Description |
| --------- | ----------- |
| [rgb.py](./rgb.py) | `RgbImage`: converts an `ImageInput` of ImageContainer into the RGB PIL image a model reads, and checks that the frames of a video share one size. |

## Examples

```python
rgb = RgbImage.from_input(ImageContainer.register(cv2.imread("frame.png"), ChannelOrder.BGR))
```
