from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from inference_engine import RuntimeKind, RuntimeSettings

from .parameters import ConceptTrackingParameters

if TYPE_CHECKING:
    from model_loader.transformers import TransformersLoader

    from .tracker import ConceptTracker


@dataclass(frozen=True, kw_only=True)
class ConceptTrackerSettings:
    """
    Everything needed to load and run a video concept tracker (SAM 3 video).

    The fields map one-to-one onto the ``concept_tracker`` section of the YAML presets under
    ``config/concept_tracker``. With ``execution.runtime`` ``ONNX`` and ``TRITON``, ``weights_path`` is an export
    directory written for that runtime by ``ConceptTrackerOnnxExporter`` of ``backends.sam3.concept_tracker_export``.

    Attributes
    ----------
    weights_path : str
        Hugging Face Hub model id or local checkpoint directory of a ``sam3_video`` checkpoint, or an export
        directory with ``ONNX`` and ``TRITON``.
    confidence_threshold : float
        Minimum detection score of a reported instance; SAM 3 scores a track once, by the detection that started it.
    parameters : ConceptTrackingParameters
        Overrides of the detection-tracking fusion.
    tracker_score_threshold : float
        Minimum per-frame tracker score (presence of the object on the frame) of a reported instance.
    is_frame_storage_on_device : bool
        Whether a whole video given to ``start_session`` is preprocessed and kept on the model device.
    is_tracking_state_on_device : bool
        Whether the per-frame outputs and memories of an offline session stay on the model device instead of the CPU.
    stream_conditioning_frame_limit : int
        Maximum number of conditioning frames per track a stream keeps in its memory: the first one and the latest
        ones.
    stream_lost_track_frame_count : int
        A stream drops a track that has had no visible instance for this many frames, so the tracks of a long stream
        stay bounded; SAM 3 has no hot start removal in streams.
    execution : RuntimeSettings
        How the tracker runs, whatever the model: device, precision, which also applies to the frames and tracking
        state, and PyTorch, ONNX Runtime or Triton. ``batch_size`` is ignored: a tracker runs one frame at a time.

    Raises
    ------
    ValueError
        If ``weights_path`` is blank, a threshold is outside ``[0, 1]``, ``stream_conditioning_frame_limit`` is below 2
        or ``stream_lost_track_frame_count`` is not positive.
    """

    weights_path: str
    confidence_threshold: float = 0.0
    parameters: ConceptTrackingParameters = field(default_factory=ConceptTrackingParameters)
    tracker_score_threshold: float = 0.0
    is_frame_storage_on_device: bool = False
    is_tracking_state_on_device: bool = False
    stream_conditioning_frame_limit: int = 8
    stream_lost_track_frame_count: int = 300
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)

    def __post_init__(self) -> None:
        if not self.weights_path.strip():
            raise ValueError("weights_path must not be blank.")
        for name, threshold in (
            ("confidence_threshold", self.confidence_threshold),
            ("tracker_score_threshold", self.tracker_score_threshold),
        ):
            if not 0.0 <= threshold <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]. got {threshold}")
        if self.stream_conditioning_frame_limit < 2:
            raise ValueError(
                f"stream_conditioning_frame_limit must be at least 2. got {self.stream_conditioning_frame_limit}"
            )
        if self.stream_lost_track_frame_count <= 0:
            raise ValueError(
                f"stream_lost_track_frame_count must be positive. got {self.stream_lost_track_frame_count}"
            )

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

    def build(self) -> "ConceptTracker":
        """
        Load the concept tracker with these settings, on the graphs of an export directory with ``ONNX`` and
        ``TRITON``.

        Returns
        -------
        ConceptTracker
            Loaded tracker.

        Raises
        ------
        ValueError
            If the checkpoint is not a SAM 3 video checkpoint, or the export was made for another runtime.
        OSError
            If the checkpoint or export cannot be found, or the checkpoint has no safetensors weights.
        """
        if self.execution.runtime is not RuntimeKind.PYTORCH:
            from ...backends.sam3.concept_tracker_export import ConceptTrackerExportLoader

            return ConceptTrackerExportLoader.load(self)
        from ...backends.sam3 import Sam3ConceptTracker

        return Sam3ConceptTracker(self)
