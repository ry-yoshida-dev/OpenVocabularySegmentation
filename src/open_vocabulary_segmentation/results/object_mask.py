from array_type import BoolArray, Float64Array
from image_container import BinaryImage
from image_tools import ImageSize

from .mask_contour_tracer import MaskContourTracer


class ObjectMask:
    """
    Base of the results describing one mask: what is read from its pixels alone.

    Attributes
    ----------
    mask : BoolArray
        Pixels of the object in the source image, shape (H, W); a field of every subclass.
    """

    mask: BoolArray

    @property
    def area(self) -> int:
        """
        Number of pixels of the object.

        Returns
        -------
        int
            Count of ``True`` pixels in ``mask``.
        """
        return int(self.mask.sum())

    @property
    def image_size(self) -> ImageSize:
        """
        Size of the source image the mask covers.

        Returns
        -------
        ImageSize
            Width and height of ``mask``.
        """
        height, width = self.mask.shape
        return ImageSize(width=width, height=height)

    @property
    def binary_image(self) -> BinaryImage:
        """
        Mask as an ``image_container.BinaryImage``, also usable as the mask prompt of a promptable segmenter or tracker.

        Returns
        -------
        BinaryImage
            Copy of ``mask``.
        """
        return BinaryImage(value=self.mask.copy())

    def to_polygons(self) -> list[Float64Array]:
        """
        Outer boundary of every connected region of the mask.

        Returns
        -------
        list[Float64Array]
            Polygon vertices as ``(x, y)`` pixel coordinates, shape (P, 2) each; holes are not traced.
        """
        return MaskContourTracer.polygons(self.mask)
