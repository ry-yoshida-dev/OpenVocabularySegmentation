from pathlib import Path
from typing import ClassVar

from inference_engine import Device, GraphExporter, GraphExportSettings, Precision, TorchRuntime
from open_vocabulary_detector import ImageSize
from PIL import Image

from ....object_prompt import ObjectPrompt
from ....video.object_tracking import ObjectTrackerSettings
from ...tracker_export import NoiseFrames, RecordedGraphs
from ..graphs import MemoryTrackerModules, MemoryTrackerTowers
from ..session import MemoryTrackingSession
from ..tracker import MemoryObjectTracker
from .manifest import TrackerExportManifest


class TrackerOnnxExporter:
    """
    Exports the image encoder, the two mask decoder heads, the memory attention and the memory encoder of a video
    tracker to ONNX, as files for ONNX Runtime or as a Triton model repository.

    The graphs are traced on the inputs they receive while the model tracks two objects, one prompted with a point and
    one with a box, through ``EXAMPLE_FRAME_COUNT`` noise frames with PyTorch, each graph on its call with the largest
    inputs (``RecordedGraphs``), so batch, token, memory frame and pointer counts stay dynamic. The processor, the
    model configuration and the weights the model keeps (``MemoryObjectTracker.save_exported``) and a
    ``TrackerExportManifest`` are saved in the export directory. In a Triton repository every
    graph gets ``max_batch_size`` 0, since none takes a batch of requests on its first axis.
    """

    EXAMPLE_FRAME_SIZE: ClassVar[tuple[int, int]] = (64, 48)
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 4
    EXAMPLE_POINT: ClassVar[tuple[float, float]] = (16.0, 12.0)
    EXAMPLE_BOX: ClassVar[tuple[float, float, float, float]] = (30.0, 20.0, 60.0, 44.0)

    def export(
        self, settings: ObjectTrackerSettings, directory: Path, export_settings: GraphExportSettings | None = None
    ) -> TrackerExportManifest:
        """
        Export the graphs of the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights_path`` and the exported ``runtime``.
        Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        settings : ObjectTrackerSettings
            Checkpoint to export; ``device`` and ``precision`` are ignored, the graphs are float32.
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten. A Triton model
            repository goes into its ``TrackerExportManifest.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : GraphExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.

        Returns
        -------
        TrackerExportManifest
            Manifest saved with the graphs.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH`` or the Triton model names are not valid directory names.
        """
        settings.check_exportable()
        model, processor = MemoryObjectTracker.load_model(settings)
        runtime: TorchRuntime = TorchRuntime(Device.CPU, Precision.FLOAT32)
        runtime.prepare_model(model)
        recorded: RecordedGraphs = RecordedGraphs(MemoryTrackerModules.of(model), runtime)
        MemoryTrackerTowers(**recorded.recorders).install(model)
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
        graphs: GraphExporter = (GraphExportSettings() if export_settings is None else export_settings).exporter(
            directory, settings.weights_path
        )
        manifest: TrackerExportManifest = TrackerExportManifest(
            source_weights_path=settings.weights_path,
            runtime=graphs.runtime,
            **recorded.export(graphs),
        )
        processor.save_pretrained(str(directory))
        MemoryObjectTracker.save_exported(model, directory)
        manifest.write(directory)
        return manifest
