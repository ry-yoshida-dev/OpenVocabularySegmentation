from dataclasses import dataclass

from inference_engine import TorchRuntime
from transformers import Sam3VideoModel

from ...memory_tracker.graphs import MemoryTrackerModules
from .modules import Sam3ConceptModules
from .video_towers import Sam3VideoTowers
from .video_vision_graph import Sam3VideoVisionGraph


@dataclass(frozen=True, eq=False)
class Sam3VideoModules:
    """
    PyTorch modules of the graphs of SAM 3 video concept tracking, wrapping one ``Sam3VideoModel``, before they are
    run or exported.

    Attributes
    ----------
    concept : Sam3ConceptModules
        Vision (``Sam3VideoVisionGraph``), text, geometry and detector modules.
    tracker : MemoryTrackerModules
        Tracker modules, without a vision module.
    """

    concept: Sam3ConceptModules
    tracker: MemoryTrackerModules

    @classmethod
    def of(cls, model: Sam3VideoModel) -> "Sam3VideoModules":
        """
        Wrap the parts of a SAM 3 video model, before ``Sam3VideoTowers.install`` replaces them.

        Parameters
        ----------
        model : Sam3VideoModel
            Loaded SAM 3 video model.

        Returns
        -------
        Sam3VideoModules
            Modules sharing the weights of ``model``.

        Raises
        ------
        TypeError
            If the model does not hold a SAM 3 detector and tracker.
        """
        concept: Sam3ConceptModules = Sam3ConceptModules.of(Sam3VideoTowers.detector_of(model))
        return cls(
            concept=Sam3ConceptModules(
                vision=Sam3VideoVisionGraph(model),
                text=concept.text,
                geometry=concept.geometry,
                detector=concept.detector,
            ),
            tracker=MemoryTrackerModules.of(Sam3VideoTowers.tracker_of(model)),
        )

    def to_towers(self, runtime: TorchRuntime) -> Sam3VideoTowers:
        """
        Run the modules with PyTorch, moving and casting them in place.

        Parameters
        ----------
        runtime : TorchRuntime
            Device and precision to run on.

        Returns
        -------
        Sam3VideoTowers
            Towers backed by ``TorchGraphRuntime``.
        """
        return Sam3VideoTowers(concept=self.concept.to_towers(runtime), tracker=self.tracker.to_towers(runtime))
