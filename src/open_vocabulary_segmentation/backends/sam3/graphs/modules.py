from dataclasses import dataclass

from inference_engine import TorchRuntime

from ...mask_decoder import SegmenterGraphModule
from ..model_outputs import Sam3ConceptModel
from .detector_graph import Sam3DetectorGraph
from .geometry_graph import Sam3GeometryGraph
from .text_graph import Sam3TextGraph
from .towers import Sam3ConceptTowers
from .vision_graph import Sam3VisionGraph


@dataclass(frozen=True, eq=False)
class Sam3ConceptModules:
    """
    PyTorch modules of the graphs of SAM 3 concept segmentation, wrapping one detector, before they are run or
    exported.

    Attributes
    ----------
    vision : SegmenterGraphModule
        Vision encoder.
    text : SegmenterGraphModule
        Text encoder.
    geometry : SegmenterGraphModule
        Geometry encoder of the boxes of one image.
    detector : SegmenterGraphModule
        DETR encoder and decoder, scoring and mask decoder.
    """

    vision: SegmenterGraphModule
    text: SegmenterGraphModule
    geometry: SegmenterGraphModule
    detector: SegmenterGraphModule

    @classmethod
    def of(cls, model: Sam3ConceptModel) -> "Sam3ConceptModules":
        """
        Wrap the parts of a detector.

        Parameters
        ----------
        model : Sam3ConceptModel
            Loaded SAM 3 detector.

        Returns
        -------
        Sam3ConceptModules
            Modules sharing the weights of ``model``.
        """
        return cls(
            vision=Sam3VisionGraph(model),
            text=Sam3TextGraph(model),
            geometry=Sam3GeometryGraph(model),
            detector=Sam3DetectorGraph(model),
        )

    def to_towers(self, runtime: TorchRuntime) -> Sam3ConceptTowers:
        """
        Run the modules with PyTorch, moving and casting them in place.

        Parameters
        ----------
        runtime : TorchRuntime
            Device and precision to run on.

        Returns
        -------
        Sam3ConceptTowers
            Towers backed by ``TorchGraphRuntime``.
        """
        return Sam3ConceptTowers(
            vision=self.vision.to_graph(runtime),
            text=self.text.to_graph(runtime),
            geometry=self.geometry.to_graph(runtime),
            detector=self.detector.to_graph(runtime),
        )
