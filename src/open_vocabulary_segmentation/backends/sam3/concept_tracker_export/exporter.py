from pathlib import Path
from typing import ClassVar

import numpy as np
from array_type import FloatArray
from geometry import Box2DFormat, Boxes2D
from inference_engine import Device, GraphExporter, GraphExportSettings, Precision, TorchRuntime
from open_vocabulary_detector import ImageSize, Prompt, TextQuery, VisualQuery, VisualReference
from PIL import Image

from ....video.concept_tracking import ConceptTrackerSettings, ConceptTrackingParameters
from ...memory_tracker.graphs import MemoryTrackerTowers
from ...tracker_export import NoiseFrames, RecordedGraphs
from ..concept_tracker import Sam3ConceptTracker
from ..concept_tracking_session import Sam3ConceptTrackingSession
from ..graphs import Sam3ConceptTowers, Sam3VideoModules, Sam3VideoTowers
from ..prompt_encoder import PromptEncoder
from .manifest import ConceptTrackerExportManifest


class ConceptTrackerOnnxExporter:
    """
    Exports the graphs of SAM 3 video concept tracking to ONNX, as files for ONNX Runtime or as a Triton model
    repository: the vision encoder with the tracker neck, the text and geometry encoders and the detector, then the
    two mask decoder heads, the memory attention and the memory encoder of the tracker.

    The model is loaded with eager attention, since the decomposition of scaled dot-product attention fails to trace
    the detector. The graphs are traced on the inputs they receive while the model tracks a text and a visual query
    (a box on the first frame) through ``EXAMPLE_FRAME_COUNT`` noise frames with PyTorch, with every detection kept
    and at most ``EXAMPLE_PARAMETERS.max_object_count`` tracks, each graph on its call with the largest inputs
    (``RecordedGraphs``). SAM 3 video decodes tracks with the three-mask head only, so the one-mask head, whose inputs
    are the same, is traced on those calls. The processor, the model configuration and the weights the model keeps
    (``Sam3ConceptTracker.save_exported``) and a ``ConceptTrackerExportManifest`` are saved in the export directory.
    In a Triton repository every graph gets ``max_batch_size`` 0, since the model sends one frame, one prompt or one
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
        self, settings: ConceptTrackerSettings, directory: Path, export_settings: GraphExportSettings | None = None
    ) -> ConceptTrackerExportManifest:
        """
        Export the graphs of the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights_path`` and the exported ``runtime``.
        Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        settings : ConceptTrackerSettings
            SAM 3 video checkpoint to export; ``device`` and ``precision`` are ignored, the graphs are float32.
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten. A Triton model
            repository goes into its ``ConceptTrackerExportManifest.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : GraphExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.

        Returns
        -------
        ConceptTrackerExportManifest
            Manifest saved with the graphs.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH`` or the Triton model names are not valid directory names.
        """
        settings.check_exportable()
        model, processor = Sam3ConceptTracker.load_model(settings, self.ATTENTION_IMPLEMENTATION)
        runtime: TorchRuntime = TorchRuntime(Device.CPU, Precision.FLOAT32)
        runtime.prepare_model(model)
        modules: Sam3VideoModules = Sam3VideoModules.of(model)
        concept: RecordedGraphs = RecordedGraphs(modules.concept, runtime)
        tracker: RecordedGraphs = RecordedGraphs(modules.tracker, runtime)
        towers: Sam3VideoTowers = Sam3VideoTowers(
            concept=Sam3ConceptTowers(**concept.recorders),
            tracker=MemoryTrackerTowers(vision=None, **tracker.recorders),
        )
        towers.install(model)
        # The example detections must start tracks whatever the weights score on noise; the fusion thresholds are
        # attributes of the model, not of the configuration saved below.
        Sam3ConceptTracker.apply_parameters(model, self.EXAMPLE_PARAMETERS)
        frames: list[Image.Image] = NoiseFrames.generate(self.EXAMPLE_FRAME_SIZE, self.EXAMPLE_FRAME_COUNT)
        session: Sam3ConceptTrackingSession = Sam3ConceptTrackingSession(
            model=model,
            processor=processor,
            inference_session=processor.init_video_session(
                video=frames, inference_device=runtime.device, dtype=runtime.dtype
            ),
            runtime=runtime,
            prompt_encoding=PromptEncoder(towers.concept, processor).encode(self._example_prompt(frames[0])),
            settings=settings,
            image_size=ImageSize.from_image(frames[0]),
            frame_count=len(frames),
        )
        for _ in session.propagate():
            pass
        graphs: GraphExporter = (GraphExportSettings() if export_settings is None else export_settings).exporter(
            directory, settings.weights_path
        )
        manifest: ConceptTrackerExportManifest = ConceptTrackerExportManifest(
            source_weights_path=settings.weights_path,
            runtime=graphs.runtime,
            **concept.export(graphs),
            **tracker.export(graphs, {"single_mask_decoder": "multi_mask_decoder"}),
        )
        processor.save_pretrained(str(directory))
        Sam3ConceptTracker.save_exported(model, directory)
        manifest.write(directory)
        return manifest

    def _example_prompt(self, reference_image: Image.Image) -> Prompt:
        boxes: Boxes2D[FloatArray] = Boxes2D.register(
            value=np.array([self.EXAMPLE_BOX], dtype=np.float64), box2d_format=Box2DFormat.XYXY
        )
        reference: VisualReference = VisualReference(image=reference_image, boxes=boxes)
        return Prompt({self.EXAMPLE_TEXT: (TextQuery(self.EXAMPLE_TEXT), VisualQuery((reference,)))})
