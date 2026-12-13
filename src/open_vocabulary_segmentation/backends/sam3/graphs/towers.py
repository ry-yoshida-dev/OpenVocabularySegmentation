from dataclasses import dataclass

from inference_engine import GraphRuntime

from .detector_graph import Sam3DetectorGraph
from .geometry_graph import Sam3GeometryGraph


@dataclass(frozen=True, eq=False)
class Sam3ConceptTowers:
    """
    Graphs SAM 3 concept segmentation runs, by any runtime.

    Attributes
    ----------
    vision : GraphRuntime
        Takes ``pixel_values`` and returns the FPN levels and position encoding of ``Sam3VisionGraph``.
    text : GraphRuntime
        Takes ``input_ids`` and ``attention_mask`` and returns ``text_features``.
    geometry : GraphRuntime
        Takes the boxes of one image and its features, and returns its geometry tokens and their mask.
    detector : GraphRuntime
        Takes the image features and one prompt row per image, and returns the outputs of ``Sam3DetectorGraph``.

    Raises
    ------
    ValueError
        If the geometry encoder or the detector takes an input that is neither its own (boxes, prompt rows) nor
        returned by the vision encoder.
    """

    vision: GraphRuntime
    text: GraphRuntime
    geometry: GraphRuntime
    detector: GraphRuntime

    def __post_init__(self) -> None:
        for name, graph, own_names in (
            ("geometry encoder", self.geometry, Sam3GeometryGraph.BOX_INPUT_NAMES),
            ("detector", self.detector, Sam3DetectorGraph.PROMPT_INPUT_NAMES),
        ):
            missing: set[str] = set(graph.input_names) - set(own_names) - set(self.vision.output_names)
            if missing:
                raise ValueError(
                    f"the vision encoder must return every feature the {name} takes. missing {sorted(missing)}"
                )
