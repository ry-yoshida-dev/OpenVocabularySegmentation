from dataclasses import dataclass
from typing import ClassVar, override

from ...export_manifest import SegmenterExportManifest


@dataclass(frozen=True, kw_only=True)
class ObjectTrackerExportManifest(SegmenterExportManifest):
    """
    What an export directory of a video tracker holds besides its parts, processor, model configuration and remaining
    weights, saved as ``MANIFEST_FILE``.

    Attributes
    ----------
    source_weights_path : str
        Checkpoint the parts were exported from, for reference.
    runtime : RuntimeKind
        ``ONNX`` when the parts are files of the directory, ``TRITON`` when they are served by Triton.
    vision : str
        Image encoder part: its file name in the directory, or its Triton model name.
    single_mask_decoder : str
        Mask decoder part with the one-mask head, named likewise.
    multi_mask_decoder : str
        Mask decoder part with the three-mask head, named likewise.
    memory_attention : str
        Memory attention part, named likewise.
    memory_encoder : str
        Memory encoder part, named likewise.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or a part name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "tracker_export.json"
    EXPORT_KIND: ClassVar[str] = "video tracker"

    vision: str
    single_mask_decoder: str
    multi_mask_decoder: str
    memory_attention: str
    memory_encoder: str

    @override
    def recorded_models(self) -> dict[str, str]:
        return {
            "vision": self.vision,
            "single_mask_decoder": self.single_mask_decoder,
            "multi_mask_decoder": self.multi_mask_decoder,
            "memory_attention": self.memory_attention,
            "memory_encoder": self.memory_encoder,
        }
