from collections.abc import Sequence

from image_container import HighBitDepth, ImageInput, PILImageContainer
from PIL import Image


class VideoFrameConverter:
    """
    Converts the frames of a whole video into the RGB PIL images the trackers read.
    """

    @staticmethod
    def to_rgb(frames: Sequence[ImageInput]) -> list[Image.Image]:
        """
        Convert the frames of a video to RGB and check that they share one size.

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
        rgb_frames: list[Image.Image] = [
            PILImageContainer.from_input(frame, high_bit_depth=HighBitDepth.STRETCH).value for frame in frames
        ]
        sizes: set[tuple[int, int]] = {frame.size for frame in rgb_frames}
        if len(sizes) != 1:
            raise ValueError(f"every frame must have the same size. got {sorted(sizes)}")
        return rgb_frames
