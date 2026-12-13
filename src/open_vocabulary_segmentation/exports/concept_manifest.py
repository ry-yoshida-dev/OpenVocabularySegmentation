from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from inference_engine import ExportManifestFile, RuntimeKind


@dataclass(frozen=True, kw_only=True)
class ConceptExportManifest:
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

    source_weights_path: str
    runtime: RuntimeKind
    vision: str
    text: str
    geometry: str
    detector: str

    def __post_init__(self) -> None:
        ExportManifestFile.require_graphs(
            self.runtime,
            {"vision": self.vision, "text": self.text, "geometry": self.geometry, "detector": self.detector},
        )

    @classmethod
    def read(cls, directory: Path) -> "ConceptExportManifest":
        """
        Read the manifest of an export directory.

        Parameters
        ----------
        directory : Path
            Export directory.

        Returns
        -------
        ConceptExportManifest
            Recorded manifest.

        Raises
        ------
        FileNotFoundError
            If the directory has no manifest.
        KeyError
            If a value is missing.
        TypeError
            If a value has the wrong type.
        ValueError
            If an enum value is unknown or a value is invalid.
        """
        document: ExportManifestFile = ExportManifestFile.read(directory, cls.MANIFEST_FILE, "SAM 3 concept segmenter")
        return cls(
            source_weights_path=document.string("source_weights_path"),
            runtime=document.enum("runtime", RuntimeKind),
            vision=document.string("vision"),
            text=document.string("text"),
            geometry=document.string("geometry"),
            detector=document.string("detector"),
        )

    def write(self, directory: Path) -> None:
        """
        Save the manifest into an export directory.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        """
        ExportManifestFile.write(directory, self.MANIFEST_FILE, self)
