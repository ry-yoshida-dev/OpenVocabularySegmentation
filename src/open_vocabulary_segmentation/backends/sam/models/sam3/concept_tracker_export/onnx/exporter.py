from pathlib import Path
from typing import ClassVar

import numpy as np
from array_type import FloatArray
from geometry import Box2DFormat, Boxes2D
from image_tools import ImageSize
from inference_engine import Device, ModelRuntime, OnnxExportSettings, Precision, TorchDevicePlacement
from model_downloader import ModelDownloader
from open_vocabulary_detector import Prompt, TextQuery, VisualQuery, VisualReference
from PIL import Image

from .......loading.checkpoint import Checkpoint
from .......video.concept_tracking import ConceptTrackerSettings, ConceptTrackingParameters
from .....memory_tracker.parts import MemoryTrackerParts, RotaryEncodingPatcher
from .....parts import SegmenterModule
from .....tracker_export import NoiseFrameGenerator, RecordedParts, TrackerOnnxSource
from ...concept_tracker import Sam3ConceptTracker
from ...concept_tracking_session import Sam3ConceptTrackingSession
from ...parts import Sam3ConceptParts, Sam3VideoParts
from ...prompt_encoder import PromptEncoder
from ...weights import SAM3_WEIGHTS
from ..loader import ConceptTrackerExportLoader
from ..models import ExportedConceptTrackerModels


class ConceptTrackerOnnxExporter:
    """
    Exports the parts of SAM 3 video concept tracking to ONNX, for ONNX Runtime or a Triton
    server: the vision encoder with the tracker neck, the text and geometry encoders and the detector, then the two mask
    decoder heads, the memory attention and the memory encoder of the tracker.

    The settings then load the export with the directory as ``weights.name`` and its ``execution.runtime``.

    The model is loaded with eager attention, since the decomposition of scaled dot-product attention fails to trace
    the detector. The parts are traced on the inputs they receive while the model tracks a text and a visual query
    (a box on the first frame) through ``EXAMPLE_FRAME_COUNT`` noise frames with PyTorch, with every detection kept
    and at most ``EXAMPLE_PARAMETERS.max_object_count`` tracks, each part on its call with the largest inputs
    (``RecordedParts``). SAM 3 video decodes tracks with the three-mask head only, so the one-mask head, whose inputs
    are the same, is traced on those calls.
    In a Triton repository every part gets ``max_batch_size`` 0, since the model sends one frame, one prompt or one
    image of boxes at a time.
    """

    EXAMPLE_FRAME_SIZE: ClassVar[tuple[int, int]] = (64, 48)
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 4
    EXAMPLE_TEXT: ClassVar[str] = "object"
    EXAMPLE_BOX: ClassVar[tuple[float, float, float, float]] = (8.0, 6.0, 40.0, 30.0)
    EXAMPLE_PARAMETERS: ClassVar[ConceptTrackingParameters] = ConceptTrackingParameters(
        detection_threshold=0.0, new_track_threshold=0.0, hotstart_delay=0, max_object_count=2
    )
    ATTENTION_IMPLEMENTATION: ClassVar[str] = "eager"

    def export(
        self,
        settings: ConceptTrackerSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ExportedConceptTrackerModels:
        """
        Export the checkpoint of ``settings``, which needs the ``onnx`` extra.

        Parameters
        ----------
        settings : ConceptTrackerSettings
            SAM 3 video checkpoint to export; the exported parts are float32 whatever ``execution``.
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        export_settings : OnnxExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ExportedConceptTrackerModels
            Exported models, as recorded in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If ``execution.runtime`` is not ``PYTORCH`` or the Triton model names are not valid directory names.
        """
        settings.execution.check_exportable()
        checkpoint: Checkpoint = Checkpoint.locate(SAM3_WEIGHTS, settings.weights, model_downloader)
        model, processor = Sam3ConceptTracker.load_model(checkpoint, self.ATTENTION_IMPLEMENTATION)
        device_placement: TorchDevicePlacement = TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
        device_placement.prepare_model(model)
        modules: Sam3VideoParts[SegmenterModule] = Sam3VideoParts.modules_of(model)
        concept: RecordedParts = RecordedParts(modules.concept, device_placement)
        tracker: RecordedParts = RecordedParts(modules.tracker, device_placement)
        parts: Sam3VideoParts[ModelRuntime] = Sam3VideoParts(
            concept=Sam3ConceptParts(**concept.recorders),
            tracker=MemoryTrackerParts(vision=None, **tracker.recorders),
        )
        parts.install(model)
        # The example detections must start tracks whatever the weights score on noise; the fusion thresholds are
        # attributes of the model, not of the configuration saved below.
        Sam3ConceptTracker.apply_parameters(model, self.EXAMPLE_PARAMETERS)
        frames: list[Image.Image] = NoiseFrameGenerator.generate(self.EXAMPLE_FRAME_SIZE, self.EXAMPLE_FRAME_COUNT)
        session: Sam3ConceptTrackingSession = Sam3ConceptTrackingSession(
            model=model,
            processor=processor,
            inference_session=processor.init_video_session(
                video=frames, inference_device=device_placement.device, dtype=device_placement.dtype
            ),
            device_placement=device_placement,
            prompt_encoding=PromptEncoder(parts.concept, processor).encode(self._example_prompt(frames[0])),
            settings=settings,
            image_size=ImageSize.from_image(frames[0]),
            frame_count=len(frames),
        )
        for _ in session.propagate():
            pass
        source: TrackerOnnxSource[ExportedConceptTrackerModels] = TrackerOnnxSource(
            exported_models_class=ExportedConceptTrackerModels,
            source_weights_path=settings.weights.name,
            onnx_models=concept.onnx_models() | tracker.onnx_models({"single_mask_decoder": "multi_mask_decoder"}),
            model=model,
            removed_modules=ConceptTrackerExportLoader.REMOVED_MODULES,
            processor=processor,
        )
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        with RotaryEncodingPatcher():
            return targets.exporter(directory, settings.weights.name).export_checkpoint(source)

    def _example_prompt(self, reference_image: Image.Image) -> Prompt:
        boxes: Boxes2D[FloatArray] = Boxes2D.register(
            value=np.array([self.EXAMPLE_BOX], dtype=np.float64), box2d_format=Box2DFormat.XYXY
        )
        reference: VisualReference = VisualReference(image=reference_image, boxes=boxes)
        return Prompt({self.EXAMPLE_TEXT: (TextQuery(self.EXAMPLE_TEXT), VisualQuery((reference,)))})
