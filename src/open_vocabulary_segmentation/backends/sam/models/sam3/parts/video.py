import dataclasses
from dataclasses import dataclass
from typing import cast

from inference_engine import ModelRuntime, TorchDevicePlacement
from transformers import Sam3Model, Sam3TrackerVideoModel, Sam3VideoModel

from ....memory_tracker.parts import MemoryTrackerParts, TrackerVisionModule
from ....parts import SegmenterModule
from .concept import Sam3ConceptParts
from .detector_adapter import DetectorAdapter
from .tracker_features_adapter import TrackerFeaturesAdapter
from .video_vision import Sam3VideoVisionModule


@dataclass(frozen=True, eq=False)
class Sam3VideoParts[PartT: SegmenterModule | ModelRuntime]:
    """
    Parts of SAM 3 video concept tracking, run in place of the detector, the tracker neck and the heavy modules of the
    tracker of a ``Sam3VideoModel``.

    The video model keeps the session, detection-track matching, the hot start and the small heads, so the tracking
    logic is the model's own. The vision part of ``concept`` also returns the tracker features, from one ViT pass.

    Attributes
    ----------
    concept : Sam3ConceptParts[PartT]
        Vision (``Sam3VideoVisionModule``), text, geometry and detector parts; the prompt encoder runs the first three.
    tracker : MemoryTrackerParts[PartT]
        Mask decoder, memory attention and memory encoder parts of the tracker, without a vision part.

    Raises
    ------
    ValueError
        If the vision part does not return the tracker features, or the tracker has a vision part of its own.
    """

    concept: Sam3ConceptParts[PartT]
    tracker: MemoryTrackerParts[PartT]

    def __post_init__(self) -> None:
        missing: set[str] = set(TrackerVisionModule.OUTPUT_NAMES) - set(self.concept.vision.output_names)
        if missing:
            raise ValueError(f"the vision part must return the tracker features. missing {sorted(missing)}")
        if self.tracker.vision is not None:
            raise ValueError("the SAM 3 tracker reads the features of the concept vision part; give it no vision.")

    @staticmethod
    def modules_of(model: Sam3VideoModel) -> "Sam3VideoParts[SegmenterModule]":
        """
        Wrap the parts of a SAM 3 video model, before ``install`` replaces them.

        Parameters
        ----------
        model : Sam3VideoModel
            Loaded SAM 3 video model.

        Returns
        -------
        Sam3VideoParts[SegmenterModule]
            Modules sharing the weights of ``model``.

        Raises
        ------
        TypeError
            If the model does not hold a SAM 3 detector and tracker.
        """
        detector: Sam3Model = Sam3VideoParts.detector_of(model)
        return Sam3VideoParts(
            concept=dataclasses.replace(
                Sam3ConceptParts.modules_of(detector), vision=Sam3VideoVisionModule(model, detector)
            ),
            tracker=MemoryTrackerParts.modules_of(Sam3VideoParts.tracker_of(model)),
        )

    def to_runtime(
        self: "Sam3VideoParts[SegmenterModule]", device_placement: TorchDevicePlacement
    ) -> "Sam3VideoParts[ModelRuntime]":
        """
        Run the modules with PyTorch, moving and casting them in place.

        Parameters
        ----------
        device_placement : TorchDevicePlacement
            Device and precision to run on.

        Returns
        -------
        Sam3VideoParts[ModelRuntime]
            Parts run by PyTorch.
        """
        return Sam3VideoParts(
            concept=self.concept.to_runtime(device_placement), tracker=self.tracker.to_runtime(device_placement)
        )

    def install(self: "Sam3VideoParts[ModelRuntime]", model: Sam3VideoModel) -> None:
        """
        Make a SAM 3 video model run these parts, replacing its detector, its tracker features and the heavy modules
        of its tracker in place.

        Parameters
        ----------
        model : Sam3VideoModel
            Loaded SAM 3 video model; the parts made from ``modules_of`` the same model keep using the replaced
            modules.

        Raises
        ------
        TypeError
            If the model does not hold a SAM 3 tracker.
        """
        self.tracker.install(self.tracker_of(model))
        # The adapters take the call signatures of the module and method they replace, not their types.
        adapters: dict[str, object] = {
            "detector_model": DetectorAdapter(self.concept.vision, self.concept.detector),
            "get_vision_features_for_tracker": TrackerFeaturesAdapter(),
        }
        for name, adapter in adapters.items():
            setattr(model, name, adapter)

    @staticmethod
    def detector_of(model: Sam3VideoModel) -> Sam3Model:
        """
        Detector of a SAM 3 video model.

        Parameters
        ----------
        model : Sam3VideoModel
            Loaded SAM 3 video model.

        Returns
        -------
        Sam3Model
            Its detector.

        Raises
        ------
        TypeError
            If the model does not hold a SAM 3 detector.
        """
        detector: object = cast(object, model.detector_model)
        if not isinstance(detector, Sam3Model):
            raise TypeError(f"unexpected SAM 3 video detector: {type(detector)}")
        return detector

    @staticmethod
    def tracker_of(model: Sam3VideoModel) -> Sam3TrackerVideoModel:
        """
        Tracker of a SAM 3 video model.

        Parameters
        ----------
        model : Sam3VideoModel
            Loaded SAM 3 video model.

        Returns
        -------
        Sam3TrackerVideoModel
            Its tracker.

        Raises
        ------
        TypeError
            If the model does not hold a SAM 3 tracker.
        """
        tracker: object = cast(object, model.tracker_model)
        if not isinstance(tracker, Sam3TrackerVideoModel):
            raise TypeError(f"unexpected SAM 3 video tracker: {type(tracker)}")
        return tracker
