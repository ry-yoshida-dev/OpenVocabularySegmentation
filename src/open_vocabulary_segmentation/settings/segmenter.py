from dataclasses import dataclass, field

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings
from open_vocabulary_detector import DetectionThresholds, DetectorSettings

from ..backends import PromptableBackend, SegmenterBackend
from ..settings import PromptableSegmenterSettings


@dataclass(frozen=True, kw_only=True)
class SegmenterSettings:
    """
    Everything ``load_segmenter`` needs to load and run a segmenter: the ``segmenter`` section of a configuration.

    The fields are the same for every backend and map one-to-one onto the YAML presets in this package, so any
    dataclass builder turns a preset into settings (enums are written by value).

    Attributes
    ----------
    backend : SegmenterBackend
        Segmenter family able to load ``weights``.
    weights : WeightsSettings
        Checkpoint to load; with ``execution.runtime`` ``ONNX`` or ``TRITON``,
        a directory written for that runtime by ``Sam3ConceptOnnxExporter`` of ``backends.sam.models.sam3.concept_export.onnx``,
        or for box-prompted backends by ``PromptableSegmenterOnnxExporter`` of ``backends.sam.mask_decoder.export.onnx``.
    thresholds : DetectionThresholds
        Post-processing thresholds of the masks.
    box_detector : DetectorSettings | None
        Open-vocabulary detector finding the boxes a box-prompted backend masks, with its own thresholds and
        execution; ``None`` for the other backends.
    execution : RuntimeSettings
        How the segmentation model runs: device, precision, images per forward pass, and PyTorch, ONNX Runtime or
        Triton. Florence-2 runs with PyTorch only.
    """

    backend: SegmenterBackend
    weights: WeightsSettings
    thresholds: DetectionThresholds
    box_detector: DetectorSettings | None = None
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)

    def promptable_settings(self) -> PromptableSegmenterSettings:
        """
        Settings of the promptable segmenter masking the detector boxes of a box-prompted backend, also to export it.

        Returns
        -------
        PromptableSegmenterSettings
            The checkpoint and execution of these settings.

        Raises
        ------
        ValueError
            If ``backend`` is not box-prompted.
        """
        promptable_backend: PromptableBackend | None = self.backend.promptable_backend
        if promptable_backend is None:
            raise ValueError(f"{self.backend} is not box-prompted and has no promptable segmenter.")
        return PromptableSegmenterSettings(backend=promptable_backend, weights=self.weights, execution=self.execution)
