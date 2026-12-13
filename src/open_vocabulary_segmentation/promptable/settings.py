from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from inference_engine import Device, ExportedGraphOptions, OnnxExecutionProvider, Precision, RuntimeKind, TritonProtocol

from ..options import PromptableBackend

if TYPE_CHECKING:
    from inference_engine import TritonModelConfig

    from .segmenter import PromptableSegmenter


@dataclass(frozen=True, kw_only=True)
class PromptableSegmenterSettings:
    """
    Everything needed to load and run a promptable segmenter, identical for every backend.

    The fields map one-to-one onto the ``promptable_segmenter`` section of the YAML presets under
    ``config/promptable``.

    Attributes
    ----------
    backend : PromptableBackend
        Model family able to load ``weights_path``.
    weights_path : str
        Hugging Face Hub model id or local checkpoint directory.
    batch_size : int
        Number of images encoded per forward pass.
    decode_batch_size : int
        Maximum number of object prompts decoded per forward pass.
    device : Device
        Device to run the model on.
    precision : Precision
        Precision of the model weights and inputs. Prompt coordinates are model inputs too: in ``bfloat16`` a point
        near the far edge of a 1024-pixel model input is rounded to a few pixels, as in the ``transformers``
        reference usage; use ``float32`` when clicks must be exact.
    runtime : RuntimeKind
        ``PYTORCH`` runs the checkpoint of ``weights_path``; ``ONNX`` and ``TRITON`` run the graphs of an export
        directory written by ``export_onnx`` or ``export_triton`` (SAM-family backends).
    onnx_providers : tuple[OnnxExecutionProvider, ...]
        ONNX Runtime providers in priority order with ``ONNX``; empty picks them from ``device``.
    triton_url : str
        ``host:port`` of the Triton server with ``TRITON``.
    triton_protocol : TritonProtocol
        Protocol of the Triton server with ``TRITON``.

    Raises
    ------
    ValueError
        If ``weights_path`` is blank, a batch size is not positive, an exported graph would run in a precision other
        than float32, ``onnx_providers`` repeats a provider or ``triton_url`` is blank.
    """

    backend: PromptableBackend
    weights_path: str
    batch_size: int = 4
    decode_batch_size: int = 64
    device: Device = Device.AUTO
    precision: Precision = Precision.FLOAT32
    runtime: RuntimeKind = RuntimeKind.PYTORCH
    onnx_providers: tuple[OnnxExecutionProvider, ...] = ()
    triton_url: str = "localhost:8000"
    triton_protocol: TritonProtocol = TritonProtocol.HTTP

    def __post_init__(self) -> None:
        if not self.weights_path.strip():
            raise ValueError("weights_path must not be blank.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {self.batch_size}")
        if self.decode_batch_size <= 0:
            raise ValueError(f"decode_batch_size must be positive. got {self.decode_batch_size}")
        if self.runtime is not RuntimeKind.PYTORCH and self.precision is not Precision.FLOAT32:
            raise ValueError(f"exported ONNX graphs run in float32 only. got {self.precision}")
        _ = self.graph_options

    @property
    def graph_options(self) -> ExportedGraphOptions:
        """
        How exported graphs run: ``onnx_providers``, ``triton_url`` and ``triton_protocol``.

        Returns
        -------
        ExportedGraphOptions
            Options opening the graphs of an export directory.

        Raises
        ------
        ValueError
            If ``onnx_providers`` repeats a provider or ``triton_url`` is blank.
        """
        return ExportedGraphOptions(
            onnx_providers=self.onnx_providers, triton_url=self.triton_url, triton_protocol=self.triton_protocol
        )

    def build(self) -> "PromptableSegmenter":
        """
        Load the promptable segmenter of ``backend`` with these settings.

        Only the sub-package of ``backend`` is imported. With ``ONNX`` and ``TRITON``, ``weights_path`` is an export
        directory whose graphs are run by ONNX Runtime or the Triton server at ``triton_url``.

        Returns
        -------
        PromptableSegmenter
            Loaded segmenter.

        Raises
        ------
        ValueError
            If the checkpoint has an architecture of another backend, or an export was made for another backend or
            runtime.
        """
        if self.runtime is not RuntimeKind.PYTORCH:
            from ..exports import PromptableExportLoader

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

    def export_onnx(self, directory: Path) -> None:
        """
        Export the image encoder and both mask decoders of the checkpoint to ONNX files that settings with
        ``runtime`` ``ONNX`` load.

        The graphs are exported in float32 from the CPU, whatever ``device`` and ``precision`` say, with a dynamic
        image batch size and dynamic prompt and token counts; the processor is saved next to them. Exporting needs
        the ``onnx`` extra.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH`` or ``backend`` is ``FLORENCE2``.
        """
        from ..exports import PromptableSegmenterOnnxExporter

        PromptableSegmenterOnnxExporter().export(self, directory)

    def export_triton(
        self, directory: Path, model_name_prefix: str | None = None, config: "TritonModelConfig | None" = None
    ) -> None:
        """
        Export the graphs of the checkpoint as three models of a Triton model repository.

        The graphs are exported as by ``export_onnx`` into ``directory/model_repository``, which a Triton server
        serves (``tritonserver --model-repository=...``). ``directory`` keeps the processor and manifest that
        settings with ``runtime`` ``TRITON`` load, the server being reached at ``triton_url``.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        model_name_prefix : str | None
            Prefix of the model names (``<prefix>_image_encoder``, ``<prefix>_single_mask_decoder`` and
            ``<prefix>_multi_mask_decoder``); None takes the last component of ``weights_path``.
        config : TritonModelConfig | None
            Instances and TensorRT of the models, and server-side batching of the image encoder; the decoders take
            the prompts of one image and are never batched by the server. None runs every request as sent with ONNX
            Runtime.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``, ``backend`` is ``FLORENCE2``, or the model names are not valid
            directory names.
        """
        from ..exports import PromptableSegmenterOnnxExporter

        PromptableSegmenterOnnxExporter().export_triton(self, directory, model_name_prefix, config)
