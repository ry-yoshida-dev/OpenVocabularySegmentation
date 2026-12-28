from dataclasses import dataclass
from typing import ClassVar, override

from ....backends import PromptableBackend
from ...export_manifest import SegmenterExportManifest


@dataclass(frozen=True, kw_only=True)
class PromptableExportManifest(SegmenterExportManifest):
    """
    What an export directory of a promptable segmenter holds besides its parts and processor, saved as
    ``MANIFEST_FILE``.

    Attributes
    ----------
    backend : PromptableBackend
        Family of the exported checkpoint.
    source_weights_path : str
        Checkpoint the parts were exported from, for reference.
    runtime : RuntimeKind
        ``ONNX`` when the parts are files of the directory, ``TRITON`` when they are served by Triton.
    image_encoder : str
        Image encoder part: its file name in the directory, or its Triton model name.
    single_mask_decoder : str
        Decoder part of the one-mask head, named likewise.
    multi_mask_decoder : str
        Decoder part of the three-mask head, named likewise.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or a part name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "promptable_export.json"
    EXPORT_KIND: ClassVar[str] = "promptable segmenter"

    backend: PromptableBackend
    image_encoder: str
    single_mask_decoder: str
    multi_mask_decoder: str

    @override
    def recorded_models(self) -> dict[str, str]:
        return {
            "image_encoder": self.image_encoder,
            "single_mask_decoder": self.single_mask_decoder,
            "multi_mask_decoder": self.multi_mask_decoder,
        }
