from collections.abc import Sequence

import numpy as np
from array_type import UInt8Array
from image_container import HighBitDepth, ImageInput, PILImageContainer
from PIL import Image


class VideoFrameConverter:
    """
    Converts the frames of a whole video into the RGB images the trackers read.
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

    @staticmethod
    def to_channels_first(rgb_frames: Sequence[Image.Image]) -> UInt8Array:
        """
        Stack RGB frames into the array a video processor reads.

        The processors of ``transformers`` take the height of frames 1 or 3 pixels high for their channels when they
        are given the frames themselves, and swap the axes of the image.

        Parameters
        ----------
        rgb_frames : Sequence[Image.Image]
            RGB frames of one size, as ``to_rgb`` returns them.

        Returns
        -------
        UInt8Array
            Pixels, shape (T, 3, H, W).
        """
        width, height = rgb_frames[0].size
        # Filled frame by frame: stacking a list would hold the whole video twice.
        stacked: UInt8Array = np.empty((len(rgb_frames), 3, height, width), dtype=np.uint8)
        for index, frame in enumerate(rgb_frames):
            stacked[index] = np.asarray(frame, dtype=np.uint8).transpose(2, 0, 1)
        return stacked
