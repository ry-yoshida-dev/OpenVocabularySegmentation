from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from inference_engine import ExportManifestFile, RuntimeKind

from ..options import PromptableBackend


@dataclass(frozen=True, kw_only=True)
class PromptableExportManifest:
    """
    What an export directory of a promptable segmenter holds besides its graphs and processor, saved as
    ``MANIFEST_FILE``.

    Attributes
    ----------
    backend : PromptableBackend
        Family of the exported checkpoint.
    source_weights_path : str
        Checkpoint the graphs were exported from, for reference.
    runtime : RuntimeKind
        ``ONNX`` when the graphs are files of the directory, ``TRITON`` when they are served by Triton.
    image_encoder : str
        Image encoder graph: its file name in the directory, or its Triton model name.
    single_mask_decoder : str
        Decoder graph of the one-mask head, named likewise.
    multi_mask_decoder : str
        Decoder graph of the three-mask head, named likewise.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or a graph name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "promptable_export.json"
    TRITON_REPOSITORY_DIRECTORY: ClassVar[str] = ExportManifestFile.TRITON_REPOSITORY_DIRECTORY

    backend: PromptableBackend
    source_weights_path: str
    runtime: RuntimeKind
    image_encoder: str
    single_mask_decoder: str
    multi_mask_decoder: str

    def __post_init__(self) -> None:
        ExportManifestFile.require_graphs(
            self.runtime,
            {
                "image_encoder": self.image_encoder,
                "single_mask_decoder": self.single_mask_decoder,
                "multi_mask_decoder": self.multi_mask_decoder,
            },
        )

    @classmethod
    def read(cls, directory: Path) -> "PromptableExportManifest":
        """
        Read the manifest of an export directory.

        Parameters
        ----------
        directory : Path
            Export directory.

        Returns
        -------
        PromptableExportManifest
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
        document: ExportManifestFile = ExportManifestFile.read(directory, cls.MANIFEST_FILE, "promptable segmenter")
        return cls(
            backend=document.enum("backend", PromptableBackend),
            source_weights_path=document.string("source_weights_path"),
            runtime=document.enum("runtime", RuntimeKind),
            image_encoder=document.string("image_encoder"),
            single_mask_decoder=document.string("single_mask_decoder"),
            multi_mask_decoder=document.string("multi_mask_decoder"),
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
