from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from inference_engine import GraphExportSettings, RuntimeKind, RuntimeSettings, TritonModelConfig

from .parameters import ConceptTrackingParameters

if TYPE_CHECKING:
    from .tracker import ConceptTracker


@dataclass(frozen=True, kw_only=True)
class ConceptTrackerSettings(RuntimeSettings):
    """
    Everything needed to load and run a video concept tracker (SAM 3 video).

    The fields map one-to-one onto the ``concept_tracker`` section of the YAML presets under
    ``config/concept_tracker``. ``device``, ``precision``, ``runtime``, ``onnx_runtime``, ``triton_url`` and
    ``triton_protocol`` are the fields of ``RuntimeSettings``; ``precision`` also applies to the frames and tracking
    state. With ``ONNX`` and ``TRITON``, ``weights_path`` is an export directory written by ``export_onnx`` or
    ``export_triton``.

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

    Raises
    ------
    ValueError
        If ``weights_path`` is blank, a threshold is outside ``[0, 1]``, ``stream_conditioning_frame_limit`` is below 2
        or ``stream_lost_track_frame_count`` is not positive, or a field of ``RuntimeSettings`` is invalid.
    """

    weights_path: str
    confidence_threshold: float = 0.0
    parameters: ConceptTrackingParameters = field(default_factory=ConceptTrackingParameters)
    tracker_score_threshold: float = 0.0
    is_frame_storage_on_device: bool = False
    is_tracking_state_on_device: bool = False
    stream_conditioning_frame_limit: int = 8
    stream_lost_track_frame_count: int = 300

    def __post_init__(self) -> None:
        super().__post_init__()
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
        """
        if self.runtime is not RuntimeKind.PYTORCH:
            from ...exports import ConceptTrackerExportLoader

            return ConceptTrackerExportLoader.load(self)
        from ...backends.sam3 import Sam3ConceptTracker

        return Sam3ConceptTracker(self)

    def export_onnx(self, directory: Path) -> None:
        """
        Export the graphs of the checkpoint to ONNX files that settings with ``runtime`` ``ONNX`` load.

        The vision encoder (with the tracker neck), the text and geometry encoders, the detector, the two mask decoder
        heads, the memory attention and the memory encoder are exported in float32 from the CPU, whatever ``device``
        and ``precision`` say; the processor and the configuration and remaining weights of the model are saved next
        to them. Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``.
        """
        from ...exports import ConceptTrackerOnnxExporter

        ConceptTrackerOnnxExporter().export(self, directory, GraphExportSettings())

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
            Serving options of the graphs, each with ``max_batch_size`` 0. None runs every request as sent with ONNX
            Runtime.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH`` or the model names are not valid directory names.
        """
        from ...exports import ConceptTrackerOnnxExporter

        export_settings: GraphExportSettings = GraphExportSettings(
            runtime=RuntimeKind.TRITON,
            triton_model_name_prefix=model_name_prefix,
            triton_model=TritonModelConfig() if config is None else config,
        )
        ConceptTrackerOnnxExporter().export(self, directory, export_settings)
