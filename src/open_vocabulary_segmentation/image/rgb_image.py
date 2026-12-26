from image_container import HighBitDepth, ImageInput, PILImageContainer
from PIL import Image


class RgbImage:
    """
    Converts the images given to segmenters and trackers into the RGB PIL images the models read.

    High bit depth grayscale images (16-bit integer, 32-bit integer and float modes) are stretched from their minimum to
    their maximum value onto 8 bits, and transparent pixels are composited over white.
    """

    @staticmethod
    def from_input(image: ImageInput) -> Image.Image:
        """
        Convert a PIL image of any mode or an ``image_container`` container of any channel order to RGB.

        Parameters
        ----------
        image : ImageInput
            Input image.

        Returns
        -------
        Image.Image
            RGB PIL image; ``image`` itself if it already is one without transparency.
        """
        return PILImageContainer.from_input(image, high_bit_depth=HighBitDepth.STRETCH).value
