from collections.abc import Sequence

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from geometry import Box2D, Box2DFormat
from image_container import BinaryImage
from image_tools import ImageSize

from .mask_bounds_calculator import MaskBoundsCalculator


class MaskStack:
    """
    Base of the results holding many masks of one image: their check, boxes, areas, union and label map.

    Attributes
    ----------
    masks : BoolArray
        Pixels of each mask in the source image, shape (N, H, W); a field of every subclass.
    image_size : ImageSize
        Size of the image the masks cover; a field of every subclass.
    pixel_xyxy : Int64Array
        Bounding box of each mask as pixel bounds with exclusive right and bottom edges, all zeros for an empty
        mask, shape (N, 4); a field of every subclass, set by ``_check_masks``.
    """

    masks: BoolArray
    image_size: ImageSize
    pixel_xyxy: Int64Array

    @property
    def areas(self) -> Int64Array:
        """
        Pixel count of every mask.

        Returns
        -------
        Int64Array
            Number of ``True`` pixels of each mask, shape (N,).
        """
        return self.masks.sum(axis=(1, 2)).astype(np.int64)

    def __len__(self) -> int:
        return int(self.masks.shape[0])

    def union_mask(self) -> BinaryImage:
        """
        Union of every mask, i.e. the foreground.

        Returns
        -------
        BinaryImage
            Pixels of any mask; empty if there is none.
        """
        return BinaryImage(value=self.masks.any(axis=0))

    def _check_masks(self) -> None:
        expected_shape: tuple[int, int] = (self.image_size.height, self.image_size.width)
        if self.masks.ndim != 3 or self.masks.shape[1:] != expected_shape:
            raise ValueError(
                f"masks must have shape (N, {expected_shape[0]}, {expected_shape[1]}). got {self.masks.shape}"
            )
        if self.masks.dtype != np.bool_:
            raise ValueError(f"masks must be boolean. got {self.masks.dtype}")
        object.__setattr__(self, "pixel_xyxy", MaskBoundsCalculator.pixel_xyxy(self.masks))

    @staticmethod
    def _check_unit_interval(name: str, values: Float64Array) -> None:
        # Asks for values inside the interval, since NaN is neither below nor above it.
        if not bool(((values >= 0.0) & (values <= 1.0)).all()):
            raise ValueError(f"{name} must be in [0, 1]. got {values.tolist()}")

    def _box_at(self, index: int) -> Box2D:
        return Box2D.register(value=self.pixel_xyxy[index].astype(np.float64), box2d_format=Box2DFormat.XYXY)

    def _label_map(self, labels: Int64Array, order: Sequence[int]) -> Int64Array:
        # Masks are drawn in ``order``, so where masks overlap the last one claims the pixel.
        label_map: Int64Array = np.full((self.image_size.height, self.image_size.width), -1, dtype=np.int64)
        for index in order:
            label_map[self.masks[index]] = labels[index]
        return label_map

    def _is_area_within(self, minimum_area: int, maximum_area: int | None) -> BoolArray:
        if minimum_area < 0:
            raise ValueError(f"minimum_area must not be negative. got {minimum_area}")
        areas: Int64Array = self.areas
        if maximum_area is None:
            return areas >= minimum_area
        if maximum_area < minimum_area:
            raise ValueError(f"maximum_area must be at least minimum_area. got {maximum_area} < {minimum_area}")
        return (areas >= minimum_area) & (areas <= maximum_area)
