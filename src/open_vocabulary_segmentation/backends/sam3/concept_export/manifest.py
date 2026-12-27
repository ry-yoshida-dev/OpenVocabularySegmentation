from dataclasses import dataclass
from typing import ClassVar, override

from ...export_manifest import SegmenterExportManifest


@dataclass(frozen=True, kw_only=True)
class ConceptExportManifest(SegmenterExportManifest):
    """
    What an export directory of SAM 3 concept segmentation holds besides its parts and processor, saved as
    ``MANIFEST_FILE``.

    Attributes
    ----------
    source_weights_path : str
        Checkpoint the parts were exported from, for reference.
    runtime : RuntimeKind
        ``ONNX`` when the parts are files of the directory, ``TRITON`` when they are served by Triton.
    vision : str
        Vision encoder part: its file name in the directory, or its Triton model name.
    text : str
        Text encoder part, named likewise.
    geometry : str
        Geometry encoder part, named likewise.
    detector : str
        Detector part, named likewise.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or a part name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "concept_export.json"
    EXPORT_KIND: ClassVar[str] = "SAM 3 concept segmenter"

    vision: str
    text: str
    geometry: str
    detector: str

    @override
    def recorded_models(self) -> dict[str, str]:
        return {"vision": self.vision, "text": self.text, "geometry": self.geometry, "detector": self.detector}
