from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from image_container import HighBitDepth, ImageInput, PILImageContainer
from image_tools import ImageSize
from PIL import Image

from .crop_box import CropBox


@dataclass(frozen=True, eq=False)
class ImageCrop:
    """
    Pixels of one crop of one of the images masks are generated for.

    Attributes
    ----------
    image_index : int
        Position of the source image in the input.
    image_size : ImageSize
        Size of the whole source image.
    box : CropBox
        Position of the crop in the source image.
    pixels : Image.Image
        RGB pixels of the crop.
    """

    image_index: int
    image_size: ImageSize
    box: CropBox
    pixels: Image.Image

    @classmethod
    def iterate(cls, images: Iterable[ImageInput], layer_count: int, overlap_ratio: float) -> Iterator["ImageCrop"]:
        """
        Cut every image into the crops of every layer, one image at a time.

        Parameters
        ----------
        images : Iterable[ImageInput]
            Input images.
        layer_count : int
            Number of crop layers after the whole image.
        overlap_ratio : float
            Overlap of neighboring crops relative to the shorter image side.

        Yields
        ------
        ImageCrop
            Crops in input order, the whole image before its smaller crops.
        """
        for image_index, image in enumerate(images):
            rgb_image: Image.Image = PILImageContainer.from_input(image, high_bit_depth=HighBitDepth.STRETCH).value
            image_size: ImageSize = ImageSize.from_image(rgb_image)
            for box in CropBox.layout(image_size, layer_count, overlap_ratio):
                yield cls(
                    image_index=image_index,
                    image_size=image_size,
                    box=box,
                    pixels=rgb_image.crop((box.x_min, box.y_min, box.x_max, box.y_max)),
                )
