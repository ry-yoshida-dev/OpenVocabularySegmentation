from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from license_kit import LicenseExpression
from PIL import Image

from ...image import ImageInput, RgbImage
from .session import TrackingSession
from .settings import ObjectTrackerSettings


@dataclass(eq=False)
class ObjectTracker(ABC):
    """
    Common base of video object trackers: segments the objects prompted on some frames in every frame of a video.

    A tracker holds the model; each video is tracked in its own ``TrackingSession``. ``start_session`` takes a
    whole video, so objects may be prompted on any frame and propagated in both directions; ``start_stream`` takes
    frames one by one as they arrive, e.g. from a camera, with bounded memory.

    Attributes
    ----------
    settings : ObjectTrackerSettings
        Backend, weights, device and precision.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    """

    settings: ObjectTrackerSettings
    license: LicenseExpression

    def start_session(self, frames: Sequence[ImageInput]) -> TrackingSession:
        """
        Start tracking in a whole video.

        Parameters
        ----------
        frames : Sequence[ImageInput]
            Frames of the video in order, all of one size.

        Raises
        ------
        ValueError
            If there is no frame or the frames differ in size.

        Returns
        -------
        TrackingSession
            Session over the video, without objects yet.
        """
        return self._start_offline(RgbImage.from_video(frames))

    def start_stream(self) -> TrackingSession:
        """
        Start tracking frames that arrive one by one.

        Returns
        -------
        TrackingSession
            Streaming session without frames and objects; feed it with ``TrackingSession.track_next``.
        """
        return self._start_streaming()

    @abstractmethod
    def _start_offline(self, frames: Sequence[Image.Image]) -> TrackingSession:
        """
        Preprocess a whole video and open a session over it.

        Parameters
        ----------
        frames : Sequence[Image.Image]
            RGB frames of one size.

        Returns
        -------
        TrackingSession
            Offline session.
        """

    @abstractmethod
    def _start_streaming(self) -> TrackingSession:
        """
        Open a streaming session.

        Returns
        -------
        TrackingSession
            Streaming session.
        """
