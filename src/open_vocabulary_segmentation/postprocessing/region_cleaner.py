from dataclasses import dataclass
from typing import ClassVar

import cv2
import numpy as np
from array_type import BoolArray, Float64Array, Int32Array, Int64Array

from ..results import MaskGenerationResult
from .box_suppressor import BoxSuppressor


@dataclass(frozen=True)
class RegionCleaner:
    """
    Removes small holes and islands from masks and the duplicates this creates, as SAM's
    ``postprocess_small_regions``.

    Regions are 8-connected. When every island of a mask is small, the largest one is kept so the mask never becomes
    empty.

    Attributes
    ----------
    minimum_area : int
        Holes and islands with fewer pixels are removed.
    iou_threshold : float
        Box IoU above which one of two cleaned masks is removed, a mask changed by the cleaning first.

    Raises
    ------
    ValueError
        If ``minimum_area`` is negative.
    """

    CONNECTIVITY: ClassVar[int] = 8

    minimum_area: int
    iou_threshold: float

    def __post_init__(self) -> None:
        if self.minimum_area < 0:
            raise ValueError(f"minimum_area must not be negative. got {self.minimum_area}")

    def clean(self, result: MaskGenerationResult) -> MaskGenerationResult:
        """
        Clean every mask of an image, then deduplicate them by box NMS.

        Parameters
        ----------
        result : MaskGenerationResult
            Masks of one image.

        Returns
        -------
        MaskGenerationResult
            Cleaned masks, those the cleaning left unchanged first.
        """
        if len(result) == 0:
            return result
        # Listed once: iterating the array again gives other views, and unchanged masks are told by identity.
        masks: list[BoolArray] = list(result.masks)
        cleaned_masks: list[BoolArray] = [self.clean_mask(mask) for mask in masks]
        preferences: Float64Array = np.array(
            [cleaned is mask for cleaned, mask in zip(cleaned_masks, masks, strict=True)], dtype=np.float64
        )
        cleaned_result: MaskGenerationResult = MaskGenerationResult(
            masks=np.stack(cleaned_masks),
            scores=result.scores,
            stability_scores=result.stability_scores,
            point_xy=result.point_xy,
            crop_xyxy=result.crop_xyxy,
            image_size=result.image_size,
        )
        return cleaned_result.select(BoxSuppressor.suppress(cleaned_result.pixel_xyxy, preferences, self.iou_threshold))

    def clean_mask(self, mask: BoolArray) -> BoolArray:
        """
        Fill the small holes of a mask, then erase its small islands.

        Parameters
        ----------
        mask : BoolArray
            Binary mask, shape (H, W).

        Returns
        -------
        BoolArray
            Cleaned mask, shape (H, W); ``mask`` itself when nothing changes.
        """
        return self._erase_islands(self._fill_holes(mask))

    def _fill_holes(self, mask: BoolArray) -> BoolArray:
        labels, areas = self._regions_of(~mask)
        is_small: BoolArray = areas < self.minimum_area
        if not bool(is_small.any()):
            return mask
        # Label 0 is the mask itself.
        is_filled: BoolArray = np.concatenate([[True], is_small])
        return is_filled[labels]

    def _erase_islands(self, mask: BoolArray) -> BoolArray:
        labels, areas = self._regions_of(mask)
        is_kept_region: BoolArray = areas >= self.minimum_area
        if bool(is_kept_region.all()):
            return mask
        if not bool(is_kept_region.any()):
            is_kept_region[int(np.argmax(areas))] = True
        # Label 0 is the background.
        is_kept: BoolArray = np.concatenate([[False], is_kept_region])
        return is_kept[labels]

    def _regions_of(self, mask: BoolArray) -> tuple[Int32Array, Int64Array]:
        # BinaryImage.connected_components is an order of magnitude slower, as it checks the values of every pixel.
        _, labels, statistics, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=self.CONNECTIVITY
        )
        return labels.astype(np.int32, copy=False), statistics[1:, cv2.CC_STAT_AREA].astype(np.int64)
