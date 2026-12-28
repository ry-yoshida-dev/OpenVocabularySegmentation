from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from image_container import ImageInput
from license_kit import LicenseExpression
from open_vocabulary_detector import Prompt, PromptKind
from PIL import Image

from ...preprocessing import VideoFrameConverter
from .session import ConceptTrackingSession
from .settings import ConceptTrackerSettings


@dataclass(eq=False)
class ConceptTracker(ABC):
    """
    Common base of video concept trackers: detects every instance of the queries of a prompt and tracks each with a
    stable identifier (SAM 3 video). Text queries are always accepted; a backend may accept visual queries too.

    Attributes
    ----------
    settings : ConceptTrackerSettings
        Weights, thresholds, device and precision.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    """

    settings: ConceptTrackerSettings
    license: LicenseExpression

    @property
    def supported_prompt_kinds(self) -> frozenset[PromptKind]:
        """
        Query kinds the tracker accepts.

        Returns
        -------
        frozenset[PromptKind]
            ``TEXT`` unless a backend accepts more.
        """
        return frozenset({PromptKind.TEXT})

    def start_session(self, frames: Sequence[ImageInput], prompt: Prompt) -> ConceptTrackingSession:
        """
        Start tracking the concepts of a prompt in a whole video.

        Parameters
        ----------
        frames : Sequence[ImageInput]
            Frames of the video in order, all of one size.
        prompt : Prompt
            Classes and their queries.

        Raises
        ------
        ValueError
            If there is no frame, the frames differ in size or the prompt has unsupported queries.

        Returns
        -------
        ConceptTrackingSession
            Session over the video.
        """
        prompt.check_kinds(self.supported_prompt_kinds, type(self).__name__)
        return self._start_offline(VideoFrameConverter.to_rgb(frames), prompt)

    def start_stream(self, prompt: Prompt) -> ConceptTrackingSession:
        """
        Start tracking the concepts of a prompt in frames that arrive one by one.

        Parameters
        ----------
        prompt : Prompt
            Classes and their queries.

        Raises
        ------
        ValueError
            If the prompt has unsupported queries.

        Returns
        -------
        ConceptTrackingSession
            Streaming session; feed it with ``ConceptTrackingSession.track_next``.
        """
        prompt.check_kinds(self.supported_prompt_kinds, type(self).__name__)
        return self._start_streaming(prompt)

    @abstractmethod
    def _start_offline(self, frames: Sequence[Image.Image], prompt: Prompt) -> ConceptTrackingSession:
        """
        Preprocess a whole video and open a session over it.

        Parameters
        ----------
        frames : Sequence[Image.Image]
            RGB frames of one size.
        prompt : Prompt
            Validated prompt.

        Returns
        -------
        ConceptTrackingSession
            Offline session.
        """

    @abstractmethod
    def _start_streaming(self, prompt: Prompt) -> ConceptTrackingSession:
        """
        Open a streaming session.

        Parameters
        ----------
        prompt : Prompt
            Validated prompt.

        Returns
        -------
        ConceptTrackingSession
            Streaming session.
        """
