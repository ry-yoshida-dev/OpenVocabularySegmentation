import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from inference_engine import (
    Device,
    GraphDestination,
    OnnxExporter,
    Precision,
    RuntimeKind,
    TorchRuntime,
    TritonModelConfig,
)
from open_vocabulary_detector import ImageSize
from PIL import Image

from ..backends.mask_decoder import SegmenterGraphModule
from ..backends.memory_tracker import MemoryObjectTracker, MemoryTrackingSession
from ..backends.memory_tracker.graphs import ExportableRotaryEncoding, MemoryTrackerModules, MemoryTrackerTowers
from ..object_prompt import ObjectPrompt
from ..video.object_tracking import ObjectTrackerSettings
from .export_targets import ExportTargets
from .graph_call_recorder import GraphCallRecorder
from .noise_frames import NoiseFrames
from .tracker_manifest import TrackerExportManifest


@dataclass(frozen=True)
class TrackerOnnxExporter:
    """
    Exports the image encoder, the two mask decoder heads, the memory attention and the memory encoder of a video
    tracker to ONNX, as files for ONNX Runtime or as a Triton model repository.

    The graphs are traced on the inputs they receive while the model tracks two objects, one prompted with a point and
    one with a box, through ``EXAMPLE_FRAME_COUNT`` noise frames with PyTorch, each graph on its call with the largest
    inputs, repeated along its dynamic axes to at least two (``GraphCallRecorder.example_inputs``), so batch, token, memory frame and pointer counts stay
    dynamic. The memory attention is traced with ``ExportableRotaryEncoding``. The processor, the model configuration
    and the weights the model keeps (``MemoryObjectTracker.save_exported``) and a ``TrackerExportManifest`` are saved
    in the export directory. In a Triton repository every graph gets ``max_batch_size`` 0, since none takes a batch of
    requests on its first axis.

    Attributes
    ----------
    exporter : OnnxExporter
        ONNX export options.
    """

    EXAMPLE_FRAME_SIZE: ClassVar[tuple[int, int]] = (64, 48)
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 4
    EXAMPLE_POINT: ClassVar[tuple[float, float]] = (16.0, 12.0)
    EXAMPLE_BOX: ClassVar[tuple[float, float, float, float]] = (30.0, 20.0, 60.0, 44.0)

    exporter: OnnxExporter = field(default_factory=OnnxExporter)

    def export(self, settings: ObjectTrackerSettings, directory: Path) -> TrackerExportManifest:
        """
        Export the graphs as ONNX files of a directory.

        Parameters
        ----------
        settings : ObjectTrackerSettings
            Checkpoint to export, with ``runtime`` ``PYTORCH``.
        directory : Path
            Directory to write; created when missing.

        Returns
        -------
        TrackerExportManifest
            Manifest written into ``directory``.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``.
        """
        self._check(settings)
        return self._export(settings, directory, ExportTargets.onnx(directory))

    def export_triton(
        self,
        settings: ObjectTrackerSettings,
        directory: Path,
        model_name_prefix: str | None = None,
        config: TritonModelConfig | None = None,
    ) -> TrackerExportManifest:
        """
        Export the graphs as five models of a Triton model repository in ``directory/model_repository``.

        Parameters
        ----------
        settings : ObjectTrackerSettings
            Checkpoint to export, with ``runtime`` ``PYTORCH``.
        directory : Path
            Directory to write; created when missing.
        model_name_prefix : str | None
            Prefix of the model names; None takes the last component of ``weights_path``.
        config : TritonModelConfig | None
            Serving options of every graph, with ``max_batch_size`` 0. None runs every request as sent with ONNX
            Runtime.

        Returns
        -------
        TrackerExportManifest
            Manifest written into ``directory``.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH`` or a model name is not a valid directory name.
        """
        self._check(settings)
        return self._export(
            settings, directory, ExportTargets.triton(directory, settings.weights_path, model_name_prefix, config)
        )

    @staticmethod
    def _check(settings: ObjectTrackerSettings) -> None:
        if settings.runtime is not RuntimeKind.PYTORCH:
            raise ValueError(f"export from a checkpoint with runtime {RuntimeKind.PYTORCH}. got {settings.runtime}")

    def _export(
        self, settings: ObjectTrackerSettings, directory: Path, targets: ExportTargets
    ) -> TrackerExportManifest:
        model, processor = MemoryObjectTracker.load_model(settings)
        runtime: TorchRuntime = TorchRuntime(Device.CPU, Precision.FLOAT32)
        runtime.prepare_model(model)
        modules: MemoryTrackerModules = MemoryTrackerModules.of(model)
        towers: MemoryTrackerTowers = modules.to_towers(runtime)
        recorders: dict[str, GraphCallRecorder] = {
            graph_field.name: GraphCallRecorder(getattr(towers, graph_field.name))
            for graph_field in dataclasses.fields(MemoryTrackerTowers)
        }
        MemoryTrackerTowers(**recorders).install(model)
        frames: list[Image.Image] = NoiseFrames.generate(self.EXAMPLE_FRAME_SIZE, self.EXAMPLE_FRAME_COUNT)
        session: MemoryTrackingSession = MemoryTrackingSession(
            model=model,
            processor=processor,
            inference_session=processor.init_video_session(
                video=frames, inference_device=runtime.device, dtype=runtime.dtype
            ),
            runtime=runtime,
            image_size=ImageSize.from_image(frames[0]),
            frame_count=len(frames),
            conditioning_frame_limit=settings.stream_conditioning_frame_limit,
        )
        session.prompt_objects(
            0,
            {
                1: ObjectPrompt.from_coordinates(positive_points=[self.EXAMPLE_POINT]),
                2: ObjectPrompt.from_coordinates(box_xyxy=self.EXAMPLE_BOX),
            },
        )
        for _ in session.propagate():
            pass
        destinations: dict[str, GraphDestination] = {}
        with ExportableRotaryEncoding():
            for name, recorder in recorders.items():
                module: SegmenterGraphModule = getattr(modules, name)
                destinations[name] = targets.unbatched.destination(name)
                self.exporter.export(
                    module.eval(),
                    recorder.example_inputs(module),
                    module.output_names,
                    module.dynamic_axes,
                    destinations[name].path,
                )
        processor.save_pretrained(str(directory))
        MemoryObjectTracker.save_exported(model, directory)
        manifest: TrackerExportManifest = TrackerExportManifest(
            source_weights_path=settings.weights_path,
            runtime=targets.runtime,
            vision=destinations["vision"].name,
            single_mask_decoder=destinations["single_mask_decoder"].name,
            multi_mask_decoder=destinations["multi_mask_decoder"].name,
            memory_attention=destinations["memory_attention"].name,
            memory_encoder=destinations["memory_encoder"].name,
        )
        manifest.write(directory)
        return manifest
