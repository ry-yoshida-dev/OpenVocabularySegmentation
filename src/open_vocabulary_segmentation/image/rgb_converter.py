from collections.abc import Sequence

from image_container import HighBitDepth, ImageInput, PILImageContainer
from PIL import Image


class RgbConverter:
    """
    Converts the images given to segmenters and trackers into the RGB PIL images the models read, all by one policy.

    Transparent pixels are composited over white, and single-channel images of more than 8 bits (16-bit, 32-bit integer
    and float modes) are stretched from their minimum to their maximum value onto 8 bits.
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
            RGB PIL image; ``image`` itself if it already is one without a transparent color.
        """
        return PILImageContainer.from_input(image, high_bit_depth=HighBitDepth.STRETCH).value

    @classmethod
    def from_video(cls, frames: Sequence[ImageInput]) -> list[Image.Image]:
        """
        Convert the frames of a whole video to RGB.

        Parameters
        ----------
        frames : Sequence[ImageInput]
            Frames in order.

        Raises
        ------
        ValueError
            If there is no frame or the frames differ in size.

        Returns
        -------
        list[Image.Image]
            RGB frames of one size, in order.
        """
        if not frames:
            raise ValueError("a video needs at least one frame.")
        rgb_frames: list[Image.Image] = [cls.from_input(frame) for frame in frames]
        sizes: set[tuple[int, int]] = {frame.size for frame in rgb_frames}
        if len(sizes) != 1:
            raise ValueError(f"every frame must have the same size. got {sorted(sizes)}")
        return rgb_frames
