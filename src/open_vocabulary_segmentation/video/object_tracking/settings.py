from dataclasses import dataclass, field

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from ...backends import ObjectTrackerBackend
from .parameters import ObjectTrackingParameters


@dataclass(frozen=True, kw_only=True)
class ObjectTrackerSettings:
    """
    Everything ``ObjectTrackerLoader`` needs to load and run a video object tracker: the ``object_tracker`` section
    of a configuration, as in the YAML presets under ``config/tracker``.

    Attributes
    ----------
    backend : ObjectTrackerBackend
        Model family able to load ``weights``.
    weights : WeightsSettings
        Checkpoint to load; with ``execution.runtime`` ``ONNX`` or ``TRITON``,
        a directory ``ObjectTrackerOnnxExporter`` of ``backends.sam.memory_tracker.export.onnx`` wrote for that runtime.
    is_frame_storage_on_device : bool
        Whether a whole video given to ``start_session`` is preprocessed and kept on the model device; faster on a
        GPU, but a preprocessed frame takes about 12 MB, so long videos are kept on the CPU by default.
    is_tracking_state_on_device : bool
        Whether the per-frame outputs and memories of an offline session stay on the model device; faster on a GPU,
        but they take about 6 MB per object and frame (with SAM 3.1, 5 MB per frame and 3 MB per group of up to 16
        objects), so they are kept on the CPU by default.
    stream_conditioning_frame_limit : int
        Maximum number of prompted frames per object a stream keeps in its memory: the first one and the latest
        ones, so re-prompting a stream again and again keeps its footprint bounded.
    parameters : ObjectTrackingParameters
        Overrides of the mask head and memory selection.
    execution : RuntimeSettings
        How the tracker runs: device, precision, which also applies to the frames and tracking state, and PyTorch,
        ONNX Runtime or Triton. Frames are tracked one at a time, whatever its ``batch_size``.

    Raises
    ------
    ValueError
        If ``stream_conditioning_frame_limit`` is below 2.
    """

    backend: ObjectTrackerBackend
    weights: WeightsSettings
    is_frame_storage_on_device: bool = False
    is_tracking_state_on_device: bool = False
    stream_conditioning_frame_limit: int = 8
    parameters: ObjectTrackingParameters = field(default_factory=ObjectTrackingParameters)
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)

    def __post_init__(self) -> None:
        if self.stream_conditioning_frame_limit < 2:
            raise ValueError(
                f"stream_conditioning_frame_limit must be at least 2. got {self.stream_conditioning_frame_limit}"
            )
