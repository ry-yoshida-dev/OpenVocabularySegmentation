from dataclasses import dataclass

from array_type import BoolArray, Float64Array
from geometry import Box2D

from .object_mask import ObjectMask


@dataclass(frozen=True, eq=False)
class GeneratedMask(ObjectMask):
    """
    One mask found by automatic mask generation.

    Attributes
    ----------
    mask : BoolArray
        Pixels of the region in the source image, shape (H, W).
    box : Box2D
        Bounding box of ``mask`` in absolute XYXY pixel coordinates with exclusive right and bottom edges.
    score : float
        Predicted IoU of the mask in ``[0, 1]``.
    stability_score : float
        Stability score of the mask in ``[0, 1]``.
    point_xy : Float64Array
        Grid point that prompted the mask, in image pixels, shape (2,).
    crop_xyxy : Float64Array
        Crop the mask was predicted in, as image pixel bounds, shape (4,).
    """

    mask: BoolArray
    box: Box2D
    score: float
    stability_score: float
    point_xy: Float64Array
    crop_xyxy: Float64Array
