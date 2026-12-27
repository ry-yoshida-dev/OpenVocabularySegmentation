from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from inference_engine import RuntimeKind, RuntimeSettings
from open_vocabulary_detector import DetectorSettings

from .options import SegmentationThresholds, SegmenterBackend

if TYPE_CHECKING:
    from model_loader.transformers import TransformersLoader

    from .promptable import PromptableSegmenterSettings
    from .segmenter import OpenVocabularySegmenter


@dataclass(frozen=True, kw_only=True)
class SegmenterSettings:
    """
    Everything needed to load and run a segmenter, identical for every backend.

    The fields map one-to-one onto the ``segmenter`` section of the YAML presets in this package, so a preset can be
    turned into settings by any dataclass builder (enums are written by value). ``box_detector`` is a nested
    ``open_vocabulary_detector`` section. ``execution`` applies to the segmentation model; the box detector has its
    own. With ``execution.runtime`` ``ONNX`` and ``TRITON``, ``weights_path`` is an export directory written for that
    runtime by ``Sam3ConceptOnnxExporter`` of ``backends.sam3.concept_export``, or for box-prompted backends by
    ``PromptableSegmenterOnnxExporter`` of ``backends.mask_decoder.export`` from ``promptable_settings()``; Florence-2
    families are not exported.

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
    execution : RuntimeSettings
        How the segmentation model runs, whatever the model: device, precision, images per forward pass, and PyTorch,
        ONNX Runtime or Triton.

    Raises
    ------
    ValueError
        If ``weights_path`` is blank, ``box_detector`` is missing for a box-prompted backend or given for another
        backend, or ``execution.runtime`` runs exported graphs of a family that is not exported.
    """

    backend: SegmenterBackend
    weights_path: str
    thresholds: SegmentationThresholds
    box_detector: DetectorSettings | None = None
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)

    def __post_init__(self) -> None:
        if not self.weights_path.strip():
            raise ValueError("weights_path must not be blank.")
        if self.backend.is_box_prompted and self.box_detector is None:
            raise ValueError(f"{self.backend} masks detected boxes and needs box_detector settings.")
        if not self.backend.is_box_prompted and self.box_detector is not None:
            raise ValueError(f"{self.backend} finds instances itself and takes no box_detector settings.")
        if self.execution.runtime is not RuntimeKind.PYTORCH and not self.backend.is_exported:
            raise ValueError(f"{self.backend} is not exported and runs with {RuntimeKind.PYTORCH} only.")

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
        OSError
            If the checkpoint or export cannot be found, or the checkpoint has no safetensors weights.
        """
        match self.backend:
            case SegmenterBackend.SAM | SegmenterBackend.SAM2 | SegmenterBackend.EDGETAM:
                from .backends.box_prompted import BoxPromptedSegmenter

                return BoxPromptedSegmenter(self)
            case SegmenterBackend.SAM3:
                if self.execution.runtime is not RuntimeKind.PYTORCH:
                    from .backends.sam3.concept_export import ConceptExportLoader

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
            The checkpoint and ``execution`` of these settings.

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
            execution=self.execution,
        )
