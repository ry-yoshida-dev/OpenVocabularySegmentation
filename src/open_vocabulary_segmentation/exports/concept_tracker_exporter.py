import dataclasses
from pathlib import Path
from typing import ClassVar

import numpy as np
from array_type import FloatArray
from geometry import Box2DFormat, Boxes2D
from inference_engine import Device, GraphExporter, GraphExportSettings, Precision, TorchRuntime
from open_vocabulary_detector import ImageSize, Prompt, TextQuery, VisualQuery, VisualReference
from PIL import Image

from ..backends.mask_decoder import SegmenterGraphModule
from ..backends.memory_tracker.graphs import ExportableRotaryEncoding, MemoryTrackerTowers
from ..backends.sam3 import PromptEncoder, Sam3ConceptTracker, Sam3ConceptTrackingSession
from ..backends.sam3.graphs import Sam3ConceptTowers, Sam3VideoModules, Sam3VideoTowers
from ..video.concept_tracking import ConceptTrackerSettings, ConceptTrackingParameters
from .concept_tracker_manifest import ConceptTrackerExportManifest
from .graph_call_recorder import GraphCallRecorder
from .noise_frames import NoiseFrames


class ConceptTrackerOnnxExporter:
    """
    Exports the graphs of SAM 3 video concept tracking to ONNX, as files for ONNX Runtime or as a Triton model
    repository: the vision encoder with the tracker neck, the text and geometry encoders and the detector, then the
    two mask decoder heads, the memory attention and the memory encoder of the tracker.

    The model is loaded with eager attention, since the decomposition of scaled dot-product attention fails to trace
    the detector. The graphs are traced on the inputs they receive while the model tracks a text and a visual query
    (a box on the first frame) through ``EXAMPLE_FRAME_COUNT`` noise frames with PyTorch, with every detection kept
    and at most ``EXAMPLE_PARAMETERS.max_object_count`` tracks, each graph on its call with the largest inputs,
    repeated along its dynamic axes to at least two (``GraphCallRecorder.example_inputs``). SAM 3 video decodes
    tracks with the three-mask head only, so the one-mask head, whose inputs are the same, is traced on those calls.
    The memory attention is traced with ``ExportableRotaryEncoding``. The processor, the model configuration and the
    weights the model keeps (``Sam3ConceptTracker.save_exported``) and a ``ConceptTrackerExportManifest`` are saved in
    the export directory. In a Triton repository every graph gets ``max_batch_size`` 0, since the model sends one
    frame, one prompt or one image of boxes at a time.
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
        self, settings: ConceptTrackerSettings, directory: Path, export_settings: GraphExportSettings
    ) -> ConceptTrackerExportManifest:
        """
        Export the graphs of the checkpoint, for Triton as eight models of the repository ``directory/model_repository``.

        Parameters
        ----------
        settings : ConceptTrackerSettings
            SAM 3 video checkpoint to export, with ``runtime`` ``PYTORCH``.
        directory : Path
            Directory to write; created when missing.
        export_settings : GraphExportSettings
            ONNX files or a Triton model repository, with the names and serving options of its models.

        Returns
        -------
        ConceptTrackerExportManifest
            Manifest written into ``directory``.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH`` or a Triton model name is not a valid directory name.
        """
        settings.check_exportable()
        return self._export(settings, directory, export_settings.exporter(directory, settings.weights_path))

    def _export(
        self, settings: ConceptTrackerSettings, directory: Path, exporter: GraphExporter
    ) -> ConceptTrackerExportManifest:
        model, processor = Sam3ConceptTracker.load_model(settings, self.ATTENTION_IMPLEMENTATION)
        runtime: TorchRuntime = TorchRuntime(Device.CPU, Precision.FLOAT32)
        runtime.prepare_model(model)
        modules: Sam3VideoModules = Sam3VideoModules.of(model)
        towers: Sam3VideoTowers = modules.to_towers(runtime)
        concept: dict[str, GraphCallRecorder] = {
            graph_field.name: GraphCallRecorder(getattr(towers.concept, graph_field.name))
            for graph_field in dataclasses.fields(Sam3ConceptTowers)
        }
        tracker: dict[str, GraphCallRecorder] = {
            graph_field.name: GraphCallRecorder(getattr(towers.tracker, graph_field.name))
            for graph_field in dataclasses.fields(MemoryTrackerTowers)
            if graph_field.name != "vision"
        }
        recorded: Sam3VideoTowers = Sam3VideoTowers(
            concept=Sam3ConceptTowers(**concept), tracker=MemoryTrackerTowers(vision=None, **tracker)
        )
        recorded.install(model)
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
            prompt_encoding=PromptEncoder(recorded.concept, processor).encode(self._example_prompt(frames[0])),
            settings=settings,
            image_size=ImageSize.from_image(frames[0]),
            frame_count=len(frames),
        )
        for _ in session.propagate():
            pass
        recorders: dict[str, tuple[SegmenterGraphModule, GraphCallRecorder]] = {
            name: (getattr(modules.concept, name), recorder) for name, recorder in concept.items()
        }
        recorders.update({name: (getattr(modules.tracker, name), recorder) for name, recorder in tracker.items()})
        recorders["single_mask_decoder"] = (modules.tracker.single_mask_decoder, tracker["multi_mask_decoder"])
        graphs: dict[str, str] = {}
        with ExportableRotaryEncoding():
            for name, (module, recorder) in recorders.items():
                graphs[name] = exporter.export(
                    name,
                    module,
                    recorder.example_inputs(module),
                    module.output_names,
                    module.dynamic_axes,
                    is_batched=False,
                )
        processor.save_pretrained(str(directory))
        Sam3ConceptTracker.save_exported(model, directory)
        manifest: ConceptTrackerExportManifest = ConceptTrackerExportManifest(
            source_weights_path=settings.weights_path,
            runtime=exporter.runtime,
            **graphs,
        )
        manifest.write(directory)
        return manifest

    def _example_prompt(self, reference_image: Image.Image) -> Prompt:
        boxes: Boxes2D[FloatArray] = Boxes2D.register(
            value=np.array([self.EXAMPLE_BOX], dtype=np.float64), box2d_format=Box2DFormat.XYXY
        )
        reference: VisualReference = VisualReference(image=reference_image, boxes=boxes)
        return Prompt({self.EXAMPLE_TEXT: (TextQuery(self.EXAMPLE_TEXT), VisualQuery((reference,)))})
