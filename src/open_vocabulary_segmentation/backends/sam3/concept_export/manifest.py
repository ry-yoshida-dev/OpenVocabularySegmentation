from dataclasses import dataclass
from typing import ClassVar, override

from inference_engine import ExportManifest


@dataclass(frozen=True, kw_only=True)
class ConceptExportManifest(ExportManifest):
    """
    What an export directory of SAM 3 concept segmentation holds besides its graphs and processor, saved as
    ``MANIFEST_FILE``.

    Attributes
    ----------
    source_weights_path : str
        Checkpoint the graphs were exported from, for reference.
    runtime : RuntimeKind
        ``ONNX`` when the graphs are files of the directory, ``TRITON`` when they are served by Triton.
    vision : str
        Vision encoder graph: its file name in the directory, or its Triton model name.
    text : str
        Text encoder graph, named likewise.
    geometry : str
        Geometry encoder graph, named likewise.
    detector : str
        Detector graph, named likewise.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or a graph name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "concept_export.json"
    EXPORT_KIND: ClassVar[str] = "SAM 3 concept segmenter"

    source_weights_path: str
    vision: str
    text: str
    geometry: str
    detector: str

    @override
    def recorded_graphs(self) -> dict[str, str]:
        return {"vision": self.vision, "text": self.text, "geometry": self.geometry, "detector": self.detector}
