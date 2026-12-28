from abc import ABC

from image_container import HighBitDepth, ImageInput, PILImageContainer
from image_tools import ImageSize
from PIL import Image


class VideoSession(ABC):
    """
    Frames of the video a tracking session works on, and the checks of the calls that read them.

    An offline session knows every frame from the start; a streaming session receives them one at a time, all of the
    size of the first.
    """

    def __init__(self, image_size: ImageSize | None, frame_count: int, is_streaming: bool) -> None:
        """
        Parameters
        ----------
        image_size : ImageSize | None
            Size of the frames; ``None`` for a stream before its first frame.
        frame_count : int
            Number of frames known to the session.
        is_streaming : bool
            Whether frames arrive through ``track_next``.
        """
        self._image_size: ImageSize | None = image_size
        self._frame_count: int = frame_count
        self._is_streaming: bool = is_streaming

    @property
    def is_streaming(self) -> bool:
        """
        Whether frames arrive through ``track_next``.

        Returns
        -------
        bool
            True for a streaming session.
        """
        return self._is_streaming

    @property
    def frame_count(self) -> int:
        """
        Number of frames of the video, or frames received so far by a stream.

        Returns
        -------
        int
            Frame count.
        """
        return self._frame_count

    @property
    def image_size(self) -> ImageSize | None:
        """
        Size of the frames.

        Returns
        -------
        ImageSize | None
            Frame size; ``None`` for a stream before its first frame.
        """
        return self._image_size

    def _require_image_size(self) -> ImageSize:
        if self._image_size is None:
            raise ValueError("the session has no frame yet.")
        return self._image_size

    def _check_propagation(self, start_frame_index: int | None, max_frame_count: int | None) -> None:
        if self._is_streaming:
            raise ValueError("a streaming session tracks frames through track_next.")
        if start_frame_index is not None and not 0 <= start_frame_index < self._frame_count:
            raise ValueError(f"start_frame_index must be in [0, {self._frame_count}). got {start_frame_index}")
        if max_frame_count is not None and max_frame_count < 0:
            raise ValueError(f"max_frame_count must not be negative. got {max_frame_count}")

    def _rgb_frame_of(self, frame: ImageInput) -> Image.Image:
        rgb_frame: Image.Image = PILImageContainer.from_input(frame, high_bit_depth=HighBitDepth.STRETCH).value
        frame_size: ImageSize = ImageSize.from_image(rgb_frame)
        if self._image_size is not None and frame_size != self._image_size:
            raise ValueError(
                f"stream frames must be {self._image_size.width}x{self._image_size.height}. "
                + f"got {frame_size.width}x{frame_size.height}"
            )
        return rgb_frame
