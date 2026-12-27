from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from inference_engine import RuntimeKind, RuntimeSettings

from ...options import TrackerBackend
from .parameters import ObjectTrackingParameters

if TYPE_CHECKING:
    from model_loader.transformers import TransformersLoader

    from .tracker import ObjectTracker


@dataclass(frozen=True, kw_only=True)
class ObjectTrackerSettings:
    """
    Everything needed to load and run a video object tracker, identical for every backend.

    The fields map one-to-one onto the ``object_tracker`` section of the YAML presets under ``config/tracker``.
    With ``execution.runtime`` ``ONNX`` and ``TRITON``, ``weights_path`` is an export directory written for that
    runtime by ``TrackerOnnxExporter`` of ``backends.memory_tracker.export``.

    Attributes
    ----------
    backend : TrackerBackend
        Model family able to load ``weights_path``.
    weights_path : str
        Hugging Face Hub model id or local checkpoint directory, or an export directory with ``ONNX`` and
        ``TRITON``.
    is_frame_storage_on_device : bool
        Whether a whole video given to ``start_session`` is preprocessed and kept on the model device; faster on a
        GPU, but a preprocessed frame takes about 12 MB, so long videos are kept on the CPU by default.
    is_tracking_state_on_device : bool
        Whether the per-frame outputs and memories of an offline session stay on the model device; faster on a GPU,
        but they take about 6 MB per object and frame, so they are kept on the CPU by default.
    stream_conditioning_frame_limit : int
        Maximum number of prompted frames per object a stream keeps in its memory: the first one and the latest
        ones, so re-prompting a stream again and again keeps its footprint bounded.
    parameters : ObjectTrackingParameters
        Overrides of the mask head and memory selection.
    execution : RuntimeSettings
        How the tracker runs, whatever the model: device, precision, which also applies to the frames and tracking
        state, and PyTorch, ONNX Runtime or Triton. ``batch_size`` is ignored: a tracker runs one frame at a time.

    Raises
    ------
    ValueError
        If ``weights_path`` is blank or ``stream_conditioning_frame_limit`` is below 2.
    """

    backend: TrackerBackend
    weights_path: str
    is_frame_storage_on_device: bool = False
    is_tracking_state_on_device: bool = False
    stream_conditioning_frame_limit: int = 8
    parameters: ObjectTrackingParameters = field(default_factory=ObjectTrackingParameters)
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)

    def __post_init__(self) -> None:
        if not self.weights_path.strip():
            raise ValueError("weights_path must not be blank.")
        if self.stream_conditioning_frame_limit < 2:
            raise ValueError(
                f"stream_conditioning_frame_limit must be at least 2. got {self.stream_conditioning_frame_limit}"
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

    def build(self) -> "ObjectTracker":
        """
        Load the tracker of ``backend`` with these settings, on the graphs of an export directory with ``ONNX`` and
        ``TRITON``.

        Returns
        -------
        ObjectTracker
            Loaded tracker.

        Raises
        ------
        ValueError
            If the checkpoint has an architecture of another backend, or the export was made for another runtime.
        OSError
            If the checkpoint or export cannot be found, or the checkpoint has no safetensors weights.
        """
        if self.execution.runtime is not RuntimeKind.PYTORCH:
            from ...backends.memory_tracker.export import TrackerExportLoader

            return TrackerExportLoader.load(self)
        match self.backend:
            case TrackerBackend.SAM2 | TrackerBackend.SAM3 | TrackerBackend.EDGETAM:
                from ...backends.memory_tracker import MemoryObjectTracker

                return MemoryObjectTracker(self)
