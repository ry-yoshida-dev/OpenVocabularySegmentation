from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from inference_engine import ExportManifest

from ..options import PromptableBackend


@dataclass(frozen=True, kw_only=True)
class PromptableExportManifest(ExportManifest):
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
    EXPORT_KIND: ClassVar[str] = "promptable segmenter"

    backend: PromptableBackend
    source_weights_path: str
    image_encoder: str
    single_mask_decoder: str
    multi_mask_decoder: str

    def recorded_graphs(self) -> Mapping[str, str]:
        """
        Name of every graph of the export.

        Returns
        -------
        Mapping[str, str]
            File names or Triton model names, by the role of the graph.
        """
        return {
            "image_encoder": self.image_encoder,
            "single_mask_decoder": self.single_mask_decoder,
            "multi_mask_decoder": self.multi_mask_decoder,
        }
