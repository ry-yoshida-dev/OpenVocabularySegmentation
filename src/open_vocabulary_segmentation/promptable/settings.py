from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from inference_engine import RuntimeKind, RuntimeSettings

from ..options import PromptableBackend

if TYPE_CHECKING:
    from model_loader.transformers import TransformersLoader

    from .segmenter import PromptableSegmenter


@dataclass(frozen=True, kw_only=True)
class PromptableSegmenterSettings:
    """
    Everything needed to load and run a promptable segmenter, identical for every backend.

    The fields map one-to-one onto the ``promptable_segmenter`` section of the YAML presets under
    ``config/promptable``. With ``execution.runtime`` ``ONNX`` and ``TRITON``, the segmenter runs the graphs of an
    export directory written by ``PromptableSegmenterOnnxExporter`` of ``backends.mask_decoder.export``
    (SAM-family backends). Prompt coordinates are model inputs too: in ``bfloat16`` a point near the far edge of a
    1024-pixel model input is rounded to a few pixels, as in the ``transformers`` reference usage; use ``float32`` when
    clicks must be exact.

    Attributes
    ----------
    backend : PromptableBackend
        Model family able to load ``weights_path``.
    weights_path : str
        Hugging Face Hub model id or local checkpoint directory.
    decode_batch_size : int
        Maximum number of object prompts decoded per forward pass.
    execution : RuntimeSettings
        How the segmenter runs, whatever the model: device, precision, images encoded per forward pass, and PyTorch,
        ONNX Runtime or Triton.

    Raises
    ------
    ValueError
        If ``weights_path`` is blank or ``decode_batch_size`` is not positive.
    """

    backend: PromptableBackend
    weights_path: str
    decode_batch_size: int = 64
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)

    def __post_init__(self) -> None:
        if not self.weights_path.strip():
            raise ValueError("weights_path must not be blank.")
        if self.decode_batch_size <= 0:
            raise ValueError(f"decode_batch_size must be positive. got {self.decode_batch_size}")

    def checkpoint_loader(self) -> "TransformersLoader":
        """
        Create the loader of ``weights_path``, which reads weights only from safetensors.

        The Hugging Face Hub is reached with the defaults of ``HubSettings``. The loader of an export directory gives
        the configuration and the processor, but no model.

        Returns
        -------
        TransformersLoader
            Loader of the configuration, the processor and the model; nothing is loaded yet.

        Raises
        ------
        ValueError
            If ``weights_path`` is on the Hub and the token in the environment is malformed.
        """
        from hugging_face_account import HubSettings
        from model_loader.transformers import TransformersLoader

        return TransformersLoader(HubSettings().pretrained_keywords(self.weights_path))

    def build(self) -> "PromptableSegmenter":
        """
        Load the promptable segmenter of ``backend`` with these settings.

        Only the sub-package of ``backend`` is imported. With ``ONNX`` and ``TRITON``, ``weights_path`` is an export
        directory whose graphs are run by ONNX Runtime or the Triton server at ``execution.triton_url``.

        Returns
        -------
        PromptableSegmenter
            Loaded segmenter.

        Raises
        ------
        ValueError
            If the checkpoint has an architecture of another backend, or an export was made for another backend or
            runtime.
        OSError
            If the checkpoint or export cannot be found, or the checkpoint has no safetensors weights.
        """
        if self.execution.runtime is not RuntimeKind.PYTORCH:
            from ..backends.mask_decoder.export import PromptableExportLoader

            return PromptableExportLoader.load(self)
        return self.segmenter_class()(self)

    def segmenter_class(self) -> type["PromptableSegmenter"]:
        """
        Segmenter class of ``backend``, importing only its sub-package.

        Returns
        -------
        type[PromptableSegmenter]
            Class of ``SamPromptableSegmenter``, ``Sam2PromptableSegmenter``, ``Sam3PromptableSegmenter``,
            ``EdgeTamPromptableSegmenter`` or ``Florence2PromptableSegmenter``.
        """
        match self.backend:
            case PromptableBackend.SAM:
                from ..backends.sam import SamPromptableSegmenter

                return SamPromptableSegmenter
            case PromptableBackend.SAM2:
                from ..backends.sam2 import Sam2PromptableSegmenter

                return Sam2PromptableSegmenter
            case PromptableBackend.SAM3:
                from ..backends.sam3 import Sam3PromptableSegmenter

                return Sam3PromptableSegmenter
            case PromptableBackend.EDGETAM:
                from ..backends.edgetam import EdgeTamPromptableSegmenter

                return EdgeTamPromptableSegmenter
            case PromptableBackend.FLORENCE2:
                from ..backends.florence2 import Florence2PromptableSegmenter

                return Florence2PromptableSegmenter
