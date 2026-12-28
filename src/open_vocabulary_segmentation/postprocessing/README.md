# postprocessing

## Overview

Turns the masks a promptable segmenter predicts into the regions of a whole image: the masks of a grid of points are
collected per crop, duplicates removed by box NMS, the crops merged, and small holes and islands removed. Masks at model
resolution are upscaled to the image here too.

## Components

| Component | Description |
| --------- | ----------- |
| [mask_generation/](./mask_generation/README.md) | `AutomaticMaskGenerator`: segments everything in an image, with its options, settings and loader. |
| [box_suppressor.py](./box_suppressor.py) | `BoxSuppressor`: greedy box NMS, used within a crop, across crops and after the cleanup. |
| [crop_merger.py](./crop_merger.py) | `CropMerger`: deduplicates the masks of all crops, preferring smaller crops, and places them in the image. |
| [mask_binarizer.py](./mask_binarizer.py) | `MaskBinarizer`: upscales the masks of SAM 3 and of the object trackers to the image and binarizes them, a few at a time. |
| [region_cleaner.py](./region_cleaner.py) | `RegionCleaner`: removes small holes and islands, then the duplicates this creates. |

## Examples

```python
result = CropMerger(iou_threshold=0.7).merge(crops, crop_results, image_size)
result = RegionCleaner(minimum_area=100, iou_threshold=0.7).clean(result)
```
