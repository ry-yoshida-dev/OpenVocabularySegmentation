from dataclasses import dataclass
from typing import cast

from transformers import Sam3Model, Sam3TrackerVideoModel, Sam3VideoModel

from ...memory_tracker.graphs import MemoryTrackerTowers, TrackerVisionGraph
from .detector_adapter import DetectorAdapter
from .towers import Sam3ConceptTowers
from .tracker_features_adapter import TrackerFeaturesAdapter


@dataclass(frozen=True, eq=False)
class Sam3VideoTowers:
    """
    Graphs SAM 3 video concept tracking runs, by any runtime, in place of the detector, the tracker neck and the heavy
    modules of the tracker of a ``Sam3VideoModel``.

    The video model keeps the session, detection-track matching, the hot start and the small heads, so the tracking
    logic is the model's own. The vision graph of ``concept`` also returns the tracker features, from one ViT pass.

    Attributes
    ----------
    concept : Sam3ConceptTowers
        Vision (``Sam3VideoVisionGraph``), text, geometry and detector graphs; the prompt encoder runs the first three.
    tracker : MemoryTrackerTowers
        Mask decoder, memory attention and memory encoder graphs of the tracker, without a vision graph.

    Raises
    ------
    ValueError
        If the vision graph does not return the tracker features, or the tracker has a vision graph of its own.
    """

    concept: Sam3ConceptTowers
    tracker: MemoryTrackerTowers

    def __post_init__(self) -> None:
        missing: set[str] = set(TrackerVisionGraph.OUTPUT_NAMES) - set(self.concept.vision.output_names)
        if missing:
            raise ValueError(f"the vision graph must return the tracker features. missing {sorted(missing)}")
        if self.tracker.vision is not None:
            raise ValueError("the SAM 3 tracker reads the features of the concept vision graph; give it no vision.")

    def install(self, model: Sam3VideoModel) -> None:
        """
        Make a SAM 3 video model run these graphs, replacing its detector, its tracker features and the heavy modules
        of its tracker in place.

        Parameters
        ----------
        model : Sam3VideoModel
            Loaded SAM 3 video model; the graphs of ``Sam3VideoModules.of`` the same model keep using the replaced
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
