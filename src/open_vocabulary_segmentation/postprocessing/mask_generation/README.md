# mask_generation

## Overview

Automatic mask generation ("segment everything"), following SAM's `SamAutomaticMaskGenerator` and working with every
SAM-family promptable segmenter (SAM, SAM 2, SAM 3, EdgeTAM). A grid of single-point prompts covers the image and, with crop
layers, overlapping crops at finer scales; crops are encoded in mini-batches, those of several
images together, and prompted in batches. Masks are kept by predicted IoU and stability, masks cut by an inner crop edge are dropped, duplicates are removed by box NMS within a
crop and across crops (preferring smaller crops), and small holes and islands can be removed.

## Components

| Component | Description |
| --------- | ----------- |
| [generator.py](./generator.py) | `AutomaticMaskGenerator`: encodes the crops, prompts their point grids, filters the masks and runs the postprocessing. |
| [options.py](./options.py) | `MaskGenerationOptions`: grid, batch, threshold, NMS, crop and cleanup parameters with SAM's names and defaults. |
| [settings.py](./settings.py) | `MaskGeneratorSettings`: promptable segmenter settings and options. |
| [loader.py](./loader.py) | `MaskGeneratorLoader`: loads the generator of the settings on its promptable segmenter. |

## Examples

```python
settings = MaskGeneratorSettings(
    segmenter=PromptableSegmenterSettings(
        backend=PromptableBackend.SAM2, weights=WeightsSettings(name="sam2.1-hiera-large")
    ),
    options=MaskGenerationOptions(points_per_side=32, crop_layer_count=1, minimum_region_area=100),
)
generator = MaskGeneratorLoader.load(settings)
regions = generator.generate(image).sort_by_area()
MaskOverlayRenderer().render_generated(source, regions).save("everything.png")
```
