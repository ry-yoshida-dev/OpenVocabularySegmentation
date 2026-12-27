from dataclasses import dataclass
from typing import ClassVar

import cv2
import numpy as np
from array_type import BoolArray, Int64Array


@dataclass(frozen=True)
class RegionCleaner:
    """
    Removes small holes and islands from binary masks, as SAM's ``remove_small_regions``.

    Regions are 8-connected. When every island of a mask is small, the largest one is kept so the mask never becomes
    empty.

    Attributes
    ----------
    minimum_area : int
        Holes and islands with fewer pixels are removed.

    Raises
    ------
    ValueError
        If ``minimum_area`` is negative.
    """

    CONNECTIVITY: ClassVar[int] = 8

    minimum_area: int

    def __post_init__(self) -> None:
        if self.minimum_area < 0:
            raise ValueError(f"minimum_area must not be negative. got {self.minimum_area}")

    def clean(self, mask: BoolArray) -> BoolArray:
        """
        Fill small holes, then erase small islands.

        Parameters
        ----------
        mask : BoolArray
            Binary mask, shape (H, W).

        Returns
        -------
        BoolArray
            Cleaned mask, shape (H, W); ``mask`` itself when nothing changes.
        """
        return self.remove(self.remove(mask, is_hole=True), is_hole=False)

    def remove(self, mask: BoolArray, is_hole: bool) -> BoolArray:
        """
        Fill the small holes of a mask, or erase its small islands.

        Parameters
        ----------
        mask : BoolArray
            Binary mask, shape (H, W).
        is_hole : bool
            True to fill background regions enclosed by the mask, False to erase mask regions disconnected from the
            rest of it.

        Returns
        -------
        BoolArray
            Mask without the small regions, shape (H, W); ``mask`` itself when nothing changes.
        """
        working_mask: np.ndarray = (mask ^ is_hole).astype(np.uint8)
        label_count, labels, statistics, _ = cv2.connectedComponentsWithStats(
            working_mask, connectivity=self.CONNECTIVITY
        )
        region_areas: Int64Array = statistics[1:, cv2.CC_STAT_AREA].astype(np.int64)
        small_labels: list[int] = [int(label) + 1 for label in np.flatnonzero(region_areas < self.minimum_area)]
        if not small_labels:
            return mask
        if is_hole:
            return np.isin(labels, [0, *small_labels])
        kept_labels: list[int] = sorted(set(range(1, label_count)) - set(small_labels))
        if not kept_labels:
            kept_labels = [int(np.argmax(region_areas)) + 1]
        return np.isin(labels, kept_labels)
