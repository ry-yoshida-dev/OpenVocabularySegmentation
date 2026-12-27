from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from inference_engine import GraphExportSettings, RuntimeKind, RuntimeSettings, TritonModelConfig

from ...options import TrackerBackend
from .parameters import ObjectTrackingParameters

if TYPE_CHECKING:
    from .tracker import ObjectTracker


@dataclass(frozen=True, kw_only=True)
class ObjectTrackerSettings(RuntimeSettings):
    """
    Everything needed to load and run a video object tracker, identical for every backend.

    The fields map one-to-one onto the ``object_tracker`` section of the YAML presets under ``config/tracker``.
    ``device``, ``precision``, ``runtime``, ``onnx_runtime``, ``triton_url`` and ``triton_protocol`` are the fields
    of ``RuntimeSettings``; ``precision`` also applies to the frames and tracking state. With ``ONNX`` and ``TRITON``,
    ``weights_path`` is an export directory written by ``export_onnx`` or ``export_triton``.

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

    Raises
    ------
    ValueError
        If ``weights_path`` is blank, ``stream_conditioning_frame_limit`` is below 2, or a field of
        ``RuntimeSettings`` is invalid.
    """

    backend: TrackerBackend
    weights_path: str
    is_frame_storage_on_device: bool = False
    is_tracking_state_on_device: bool = False
    stream_conditioning_frame_limit: int = 8
    parameters: ObjectTrackingParameters = field(default_factory=ObjectTrackingParameters)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.weights_path.strip():
            raise ValueError("weights_path must not be blank.")
        if self.stream_conditioning_frame_limit < 2:
            raise ValueError(
                f"stream_conditioning_frame_limit must be at least 2. got {self.stream_conditioning_frame_limit}"
            )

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
        """
        if self.runtime is not RuntimeKind.PYTORCH:
            from ...exports import TrackerExportLoader

            return TrackerExportLoader.load(self)
        match self.backend:
            case TrackerBackend.SAM2 | TrackerBackend.SAM3 | TrackerBackend.EDGETAM:
                from ...backends.memory_tracker import MemoryObjectTracker

                return MemoryObjectTracker(self)

    def export_onnx(self, directory: Path) -> None:
        """
        Export the graphs of the checkpoint to ONNX files that settings with ``runtime`` ``ONNX`` load.

        The image encoder, the two mask decoder heads, the memory attention and the memory encoder are exported in
        float32 from the CPU, whatever ``device`` and ``precision`` say; the processor and the configuration and
        remaining weights of the model are saved next to them. Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``.
        """
        from ...exports import TrackerOnnxExporter

        TrackerOnnxExporter().export(self, directory, GraphExportSettings())

    def export_triton(
        self, directory: Path, model_name_prefix: str | None = None, config: TritonModelConfig | None = None
    ) -> None:
        """
        Export the graphs of the checkpoint as models of a Triton model repository.

        The graphs are exported as by ``export_onnx`` into ``directory/model_repository``, which a Triton server
        serves. ``directory`` keeps the processor, the remaining weights and the manifest that settings with
        ``runtime`` ``TRITON`` load, the server being reached at ``triton_url``.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        model_name_prefix : str | None
            Prefix of the model names (``<prefix>_<graph>``); None takes the last component of ``weights_path``,
            without the suffix of a local file.
        config : TritonModelConfig | None
            Serving options of the image encoder; the other graphs always get ``max_batch_size`` 0. None runs every
            request as sent with ONNX Runtime.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH`` or the model names are not valid directory names.
        """
        from ...exports import TrackerOnnxExporter

        export_settings: GraphExportSettings = GraphExportSettings(
            runtime=RuntimeKind.TRITON,
            triton_model_name_prefix=model_name_prefix,
            triton_model=TritonModelConfig() if config is None else config,
        )
        TrackerOnnxExporter().export(self, directory, export_settings)
