from pathlib import Path
from typing import ClassVar

from image_tools import ImageSize
from inference_engine import Device, OnnxExportSettings, Precision, TorchDevicePlacement
from model_downloader import ModelDownloader
from PIL import Image

from ......loading.checkpoint import Checkpoint
from ......prompt import ObjectPrompt
from ......video.object_tracking import ObjectTrackerSettings
from ....tracker_export import NoiseFrameGenerator, RecordedParts, TrackerOnnxSource
from ...parts import MemoryTrackerParts, RotaryEncodingPatcher
from ...session import MemoryTrackingSession
from ...tracker import MemoryObjectTracker
from ..loader import ObjectTrackerExportLoader
from ..models import ExportedObjectTrackerModels


class ObjectTrackerOnnxExporter:
    """
    Exports the image encoder, the two mask decoder heads, the memory attention and the memory encoder of a video
    tracker to ONNX, for ONNX Runtime or a Triton server.

    The settings then load the export with the directory as ``weights.name`` and its ``execution.runtime``.

    The parts are traced on the inputs they receive while the model tracks two objects, one prompted with a point and
    one with a box, through ``EXAMPLE_FRAME_COUNT`` noise frames with PyTorch, each part on its call with the largest
    inputs (``RecordedParts``), so batch, token, memory frame and pointer counts stay dynamic. In a Triton repository
    every part gets ``max_batch_size`` 0, since none takes a batch of requests on its first axis.
    """

    EXAMPLE_FRAME_SIZE: ClassVar[tuple[int, int]] = (64, 48)
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 4
    EXAMPLE_POINT: ClassVar[tuple[float, float]] = (16.0, 12.0)
    EXAMPLE_BOX: ClassVar[tuple[float, float, float, float]] = (30.0, 20.0, 60.0, 44.0)

    def export(
        self,
        settings: ObjectTrackerSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ExportedObjectTrackerModels:
        """
        Export the checkpoint of ``settings``, which needs the ``onnx`` extra.

        Parameters
        ----------
        settings : ObjectTrackerSettings
            Checkpoint to export; the exported parts are float32 whatever ``execution``.
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        export_settings : OnnxExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ExportedObjectTrackerModels
            Exported models, as recorded in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If ``execution.runtime`` is not ``PYTORCH`` or the Triton model names are not valid directory names.
        """
        settings.execution.check_exportable()
        checkpoint: Checkpoint = Checkpoint.locate(settings.backend.catalog, settings.weights, model_downloader)
        model, processor = MemoryObjectTracker.load_model(settings.backend, checkpoint)
        device_placement: TorchDevicePlacement = TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
        device_placement.prepare_model(model)
        recorded: RecordedParts = RecordedParts(MemoryTrackerParts.modules_of(model), device_placement)
        MemoryTrackerParts(**recorded.recorders).install(model)
        frames: list[Image.Image] = NoiseFrameGenerator.generate(self.EXAMPLE_FRAME_SIZE, self.EXAMPLE_FRAME_COUNT)
        session: MemoryTrackingSession = MemoryTrackingSession(
            model=model,
            processor=processor,
            inference_session=processor.init_video_session(
                video=frames, inference_device=device_placement.device, dtype=device_placement.dtype
            ),
            device_placement=device_placement,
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
        source: TrackerOnnxSource[ExportedObjectTrackerModels] = TrackerOnnxSource(
            exported_models_class=ExportedObjectTrackerModels,
            source_weights_path=settings.weights.name,
            onnx_models=recorded.onnx_models(),
            model=model,
            removed_modules=ObjectTrackerExportLoader.REMOVED_MODULES,
            processor=processor,
        )
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        with RotaryEncodingPatcher():
            return targets.exporter(directory, settings.weights.name).export_checkpoint(source)
