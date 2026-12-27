from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from inference_engine import GraphExportSettings, RuntimeKind, RuntimeSettings, TritonModelConfig
from open_vocabulary_detector import DetectorSettings

from .options import SegmentationThresholds, SegmenterBackend

if TYPE_CHECKING:
    from .promptable import PromptableSegmenterSettings
    from .segmenter import OpenVocabularySegmenter


@dataclass(frozen=True, kw_only=True)
class SegmenterSettings(RuntimeSettings):
    """
    Everything needed to load and run a segmenter, identical for every backend.

    The fields map one-to-one onto the ``segmenter`` section of the YAML presets in this package, so a preset can be
    turned into settings by any dataclass builder (enums are written by value). ``box_detector`` is a nested
    ``open_vocabulary_detector`` section. ``device``, ``precision``, ``runtime``, ``onnx_runtime``, ``triton_url``
    and ``triton_protocol`` are the fields of ``RuntimeSettings`` and apply to the segmentation model; the box
    detector has its own. With ``ONNX`` and ``TRITON``, ``weights_path`` is an export directory written by
    ``export_onnx`` or ``export_triton``; Florence-2 families are not exported.

    Attributes
    ----------
    backend : SegmenterBackend
        Segmenter family able to load ``weights_path``.
    weights_path : str
        Hugging Face Hub model id or local checkpoint directory, or an export directory with ``ONNX`` and
        ``TRITON``.
    thresholds : SegmentationThresholds
        Post-processing thresholds of the masks.
    box_detector : DetectorSettings | None
        Open-vocabulary detector finding the boxes a box-prompted backend masks; ``None`` for the other backends.
        Its own thresholds select the boxes.
    batch_size : int
        Number of images per forward pass.

    Raises
    ------
    ValueError
        If ``weights_path`` is blank, ``batch_size`` is not positive, ``box_detector`` is missing for a box-prompted
        backend or given for another backend, ``runtime`` runs exported graphs of a family that is not exported, or
        a field of ``RuntimeSettings`` is invalid.
    """

    backend: SegmenterBackend
    weights_path: str
    thresholds: SegmentationThresholds
    box_detector: DetectorSettings | None = None
    batch_size: int = 4

    def __post_init__(self) -> None:
        if not self.weights_path.strip():
            raise ValueError("weights_path must not be blank.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {self.batch_size}")
        if self.backend.is_box_prompted and self.box_detector is None:
            raise ValueError(f"{self.backend} masks detected boxes and needs box_detector settings.")
        if not self.backend.is_box_prompted and self.box_detector is not None:
            raise ValueError(f"{self.backend} finds instances itself and takes no box_detector settings.")
        if self.runtime is not RuntimeKind.PYTORCH and not self.backend.is_exported:
            raise ValueError(f"{self.backend} is not exported and runs with {RuntimeKind.PYTORCH} only.")
        super().__post_init__()

    def build(self) -> "OpenVocabularySegmenter":
        """
        Load the segmenter of ``backend`` with these settings.

        Only the sub-package of ``backend`` is imported. Box-prompted backends also build their ``box_detector`` and
        the promptable segmenter masking its boxes, from ``promptable_settings``. With ``ONNX`` and ``TRITON``, SAM 3
        runs the graphs of its export directory.

        Returns
        -------
        OpenVocabularySegmenter
            Loaded segmenter.

        Raises
        ------
        ValueError
            If the checkpoint has an architecture of another backend, or an export was made for another runtime.
        """
        match self.backend:
            case SegmenterBackend.SAM | SegmenterBackend.SAM2 | SegmenterBackend.EDGETAM:
                from .backends.box_prompted import BoxPromptedSegmenter

                return BoxPromptedSegmenter(self)
            case SegmenterBackend.SAM3:
                if self.runtime is not RuntimeKind.PYTORCH:
                    from .exports import ConceptExportLoader

                    return ConceptExportLoader.load(self)
                from .backends.sam3 import Sam3Segmenter

                return Sam3Segmenter(self)
            case SegmenterBackend.FLORENCE2:
                from .backends.florence2 import Florence2Segmenter

                return Florence2Segmenter(self)
            case SegmenterBackend.FLORENCE2_REFERRING:
                from .backends.florence2 import Florence2ReferringSegmenter

                return Florence2ReferringSegmenter(self)

    def promptable_settings(self) -> "PromptableSegmenterSettings":
        """
        Settings of the promptable segmenter masking the detector boxes of a box-prompted backend.

        Returns
        -------
        PromptableSegmenterSettings
            The checkpoint, batch size and every field of ``RuntimeSettings`` of these settings.

        Raises
        ------
        ValueError
            If ``backend`` is not box-prompted.
        """
        from .promptable import PromptableSegmenterSettings

        promptable_backend = self.backend.promptable_backend
        if promptable_backend is None:
            raise ValueError(f"{self.backend} is not box-prompted and has no promptable segmenter.")
        return PromptableSegmenterSettings(
            backend=promptable_backend,
            weights_path=self.weights_path,
            batch_size=self.batch_size,
            device=self.device,
            precision=self.precision,
            runtime=self.runtime,
            onnx_runtime=self.onnx_runtime,
            triton_url=self.triton_url,
            triton_protocol=self.triton_protocol,
        )

    def export_onnx(self, directory: Path) -> None:
        """
        Export the graphs of the checkpoint to ONNX files that settings with ``runtime`` ``ONNX`` load.

        SAM 3 exports its vision, text, geometry and detector graphs; box-prompted backends export the graphs of their
        promptable segmenter (``PromptableSegmenterSettings.export_onnx``), their box detector being built from its
        own settings. The graphs are exported in float32 from the CPU, whatever ``device`` and ``precision`` say; the
        processor is saved next to them. Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH`` or ``backend`` is not exported.
        """
        if self.backend.is_box_prompted:
            self.promptable_settings().export_onnx(directory)
            return
        from .exports import Sam3ConceptOnnxExporter

        Sam3ConceptOnnxExporter().export(self, directory, GraphExportSettings())

    def export_triton(
        self, directory: Path, model_name_prefix: str | None = None, config: TritonModelConfig | None = None
    ) -> None:
        """
        Export the graphs of the checkpoint as models of a Triton model repository.

        The graphs are exported as by ``export_onnx`` into ``directory/model_repository``, which a Triton server
        serves (``tritonserver --model-repository=...``). ``directory`` keeps the processor and manifest that
        settings with ``runtime`` ``TRITON`` load, the server being reached at ``triton_url``.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        model_name_prefix : str | None
            Prefix of the model names (``<prefix>_<graph>``); None takes the last component of ``weights_path``,
            without the suffix of a local file.
        config : TritonModelConfig | None
            Serving options of the models taking a batch of requests (the image encoder, and the SAM 3 text
            encoder); the others always get ``max_batch_size`` 0. None runs every request as sent with ONNX Runtime.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``, ``backend`` is not exported, or the model names are not valid
            directory names.
        """
        if self.backend.is_box_prompted:
            self.promptable_settings().export_triton(directory, model_name_prefix, config)
            return
        from .exports import Sam3ConceptOnnxExporter

        export_settings: GraphExportSettings = GraphExportSettings(
            runtime=RuntimeKind.TRITON,
            triton_model_name_prefix=model_name_prefix,
            triton_model=TritonModelConfig() if config is None else config,
        )
        Sam3ConceptOnnxExporter().export(self, directory, export_settings)
