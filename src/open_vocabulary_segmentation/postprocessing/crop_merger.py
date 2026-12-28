from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from image_tools import ImageSize

from ..preprocessing import CropBox
from ..results import MaskGenerationResult
from .box_suppressor import BoxSuppressor


@dataclass(frozen=True)
class CropMerger:
    """
    Merges the masks of the crops of one image, preferring those of smaller crops among duplicates.

    Attributes
    ----------
    iou_threshold : float
        Box IoU above which a mask of a larger crop is removed in favor of one of a smaller crop.
    """

    iou_threshold: float

    def merge(
        self, crops: Sequence[CropBox], crop_results: Sequence[MaskGenerationResult], image_size: ImageSize
    ) -> MaskGenerationResult:
        """
        Deduplicate the masks of all crops by box NMS and place the kept ones in full-image masks.

        Parameters
        ----------
        crops : Sequence[CropBox]
            Crops of the image.
        crop_results : Sequence[MaskGenerationResult]
            Masks of each crop, in crop pixels.
        image_size : ImageSize
            Size of the whole image.

        Returns
        -------
        MaskGenerationResult
            Masks at the size of the image, in the order of the crops.
        """
        crop_indices: Int64Array = np.repeat(np.arange(len(crops)), [len(result) for result in crop_results])
        image_xyxy: Int64Array = np.concatenate(
            [
                result.pixel_xyxy + np.array([crop.x_min, crop.y_min, crop.x_min, crop.y_min], dtype=np.int64)
                for crop, result in zip(crops, crop_results, strict=True)
            ]
        )
        crop_preferences: Float64Array = np.array([1.0 / crop.area for crop in crops], dtype=np.float64)
        kept_indices: Int64Array = np.sort(
            BoxSuppressor.suppress(image_xyxy, crop_preferences[crop_indices], self.iou_threshold)
        )
        crop_masks: list[BoolArray] = [mask for result in crop_results for mask in result.masks]
        masks: BoolArray = np.zeros((len(kept_indices), image_size.height, image_size.width), dtype=np.bool_)
        for position, index in enumerate(kept_indices.tolist()):
            crop: CropBox = crops[int(crop_indices[index])]
            masks[position, crop.y_min : crop.y_max, crop.x_min : crop.x_max] = crop_masks[index]
        return MaskGenerationResult(
            masks=masks,
            scores=np.concatenate([result.scores for result in crop_results])[kept_indices],
            stability_scores=np.concatenate([result.stability_scores for result in crop_results])[kept_indices],
            point_xy=np.concatenate([result.point_xy for result in crop_results])[kept_indices],
            crop_xyxy=np.concatenate([result.crop_xyxy for result in crop_results])[kept_indices],
            image_size=image_size,
        )
