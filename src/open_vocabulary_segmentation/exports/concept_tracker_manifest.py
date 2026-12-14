from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from inference_engine import ExportManifestFile, RuntimeKind


@dataclass(frozen=True, kw_only=True)
class ConceptTrackerExportManifest:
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

    source_weights_path: str
    runtime: RuntimeKind
    vision: str
    text: str
    geometry: str
    detector: str
    single_mask_decoder: str
    multi_mask_decoder: str
    memory_attention: str
    memory_encoder: str

    def __post_init__(self) -> None:
        ExportManifestFile.require_graphs(
            self.runtime,
            {
                "vision": self.vision,
                "text": self.text,
                "geometry": self.geometry,
                "detector": self.detector,
                "single_mask_decoder": self.single_mask_decoder,
                "multi_mask_decoder": self.multi_mask_decoder,
                "memory_attention": self.memory_attention,
                "memory_encoder": self.memory_encoder,
            },
        )

    @classmethod
    def read(cls, directory: Path) -> "ConceptTrackerExportManifest":
        """
        Read the manifest of an export directory.

        Parameters
        ----------
        directory : Path
            Export directory.

        Returns
        -------
        ConceptTrackerExportManifest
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
        document: ExportManifestFile = ExportManifestFile.read(directory, cls.MANIFEST_FILE, "video concept tracker")
        return cls(
            source_weights_path=document.string("source_weights_path"),
            runtime=document.enum("runtime", RuntimeKind),
            vision=document.string("vision"),
            text=document.string("text"),
            geometry=document.string("geometry"),
            detector=document.string("detector"),
            single_mask_decoder=document.string("single_mask_decoder"),
            multi_mask_decoder=document.string("multi_mask_decoder"),
            memory_attention=document.string("memory_attention"),
            memory_encoder=document.string("memory_encoder"),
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
