from dataclasses import dataclass, field

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from .parameters import ConceptTrackingParameters


@dataclass(frozen=True, kw_only=True)
class ConceptTrackerSettings:
    """
    Everything ``ConceptTrackerLoader`` needs to load and run a video concept tracker (SAM 3 video): the
    ``concept_tracker`` section of a configuration, as in the YAML presets under ``config/concept_tracker``.

    Attributes
    ----------
    weights : WeightsSettings
        Checkpoint to load, of a ``sam3_video`` model; with
        ``execution.runtime`` ``ONNX`` or ``TRITON``, a directory ``ConceptTrackerOnnxExporter`` of
        ``backends.sam.models.sam3.concept_tracker_export.onnx`` wrote for that runtime.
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
        How the tracker runs: device, precision, which also applies to the frames and tracking state, and PyTorch,
        ONNX Runtime or Triton. Frames are tracked one at a time, whatever its ``batch_size``.

    Raises
    ------
    ValueError
        If a threshold is outside ``[0, 1]``, ``stream_conditioning_frame_limit`` is below 2
        or ``stream_lost_track_frame_count`` is not positive.
    """

    weights: WeightsSettings
    confidence_threshold: float = 0.0
    parameters: ConceptTrackingParameters = field(default_factory=ConceptTrackingParameters)
    tracker_score_threshold: float = 0.0
    is_frame_storage_on_device: bool = False
    is_tracking_state_on_device: bool = False
    stream_conditioning_frame_limit: int = 8
    stream_lost_track_frame_count: int = 300
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)

    def __post_init__(self) -> None:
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
