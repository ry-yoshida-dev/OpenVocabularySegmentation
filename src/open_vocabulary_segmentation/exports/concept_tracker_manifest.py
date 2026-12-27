from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from inference_engine import ExportManifest


@dataclass(frozen=True, kw_only=True)
class ConceptTrackerExportManifest(ExportManifest):
    """
    What an export directory of the SAM 3 video concept tracker holds besides its graphs, processor, model
    configuration and remaining weights, saved as ``MANIFEST_FILE``.

    Attributes
    ----------
    source_weights_path : str
        Checkpoint the graphs were exported from, for reference.
    runtime : RuntimeKind
        ``ONNX`` when the graphs are files of the directory, ``TRITON`` when they are served by Triton.
    vision : str
        Vision encoder graph, giving the detector and tracker features: its file name in the directory, or its Triton
        model name.
    text : str
        Text encoder graph, named likewise.
    geometry : str
        Geometry encoder graph, named likewise.
    detector : str
        Detector graph, named likewise.
    single_mask_decoder : str
        Tracker mask decoder graph with the one-mask head, named likewise.
    multi_mask_decoder : str
        Tracker mask decoder graph with the three-mask head, named likewise.
    memory_attention : str
        Memory attention graph, named likewise.
    memory_encoder : str
        Memory encoder graph, named likewise.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or a graph name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "concept_tracker_export.json"
    EXPORT_KIND: ClassVar[str] = "video concept tracker"

    source_weights_path: str
    vision: str
    text: str
    geometry: str
    detector: str
    single_mask_decoder: str
    multi_mask_decoder: str
    memory_attention: str
    memory_encoder: str

    def recorded_graphs(self) -> Mapping[str, str]:
        """
        Name of every graph of the export.

        Returns
        -------
        Mapping[str, str]
            File names or Triton model names, by the role of the graph.
        """
        return {
            "vision": self.vision,
            "text": self.text,
            "geometry": self.geometry,
            "detector": self.detector,
            "single_mask_decoder": self.single_mask_decoder,
            "multi_mask_decoder": self.multi_mask_decoder,
            "memory_attention": self.memory_attention,
            "memory_encoder": self.memory_encoder,
        }
