from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import ModelRuntime, TorchRuntime
from model_downloader import ModelDownloader
from transformers import (
    EdgeTamVideoConfig,
    EdgeTamVideoModel,
    Sam2VideoConfig,
    Sam2VideoModel,
    Sam2VideoProcessor,
    Sam3TrackerVideoConfig,
    Sam3TrackerVideoModel,
    Sam3TrackerVideoProcessor,
)

from ....backends import TrackerBackend
from ....video.object_tracking import ObjectTrackerSettings
from ...checkpoint import Checkpoint
from ...exported_model_weights import ExportedModelWeights
from ..model_types import MemoryTrackerModel, MemoryTrackerProcessor
from ..parts import MemoryTrackerParts
from ..tracker import MemoryObjectTracker
from .manifest import TrackerExportManifest


class TrackerExportLoader:
    """
    Creates the video tracker of an export directory, its parts run by ONNX Runtime or by a Triton server.

    The model is rebuilt from the configuration and the remaining weights the export saved, without the weights of the
    exported modules.
    """

    REMOVED_MODULES: ClassVar[Sequence[str]] = ("vision_encoder",)

    @classmethod
    def load(
        cls, settings: ObjectTrackerSettings, model_downloader: ModelDownloader | None = None
    ) -> MemoryObjectTracker:
        """
        Load the tracker of an export directory.

        Parameters
        ----------
        settings : ObjectTrackerSettings
            Export directory as ``weights.name``, with the ``execution.runtime`` the export was made for. Its
            device and precision also run the rest of the model.
        model_downloader : ModelDownloader | None
            Downloader whose use policy is checked for the weights the export was made from; None checks no use.

        Returns
        -------
        MemoryObjectTracker
            Tracker on the exported parts.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If the export was made for another runtime or another backend.
        """
        directory: Path = Path(settings.weights.name)
        manifest: TrackerExportManifest = TrackerExportManifest.read(directory)
        parts: MemoryTrackerParts[ModelRuntime] = MemoryTrackerParts(
            **manifest.open_models(settings.execution, directory)
        )
        checkpoint: Checkpoint = Checkpoint.of_export(
            settings.backend.catalog, settings.weights, manifest.source_weights_path, model_downloader
        )
        runtime: TorchRuntime = TorchRuntime(settings.execution.device, settings.execution.precision)
        model, processor = cls._rebuild(settings.backend, checkpoint, parts)
        runtime.prepare_model(model)
        return MemoryObjectTracker(
            settings=settings, license=checkpoint.license, model=model, processor=processor, runtime=runtime
        )

    @classmethod
    def _rebuild(
        cls, backend: TrackerBackend, checkpoint: Checkpoint, parts: MemoryTrackerParts[ModelRuntime]
    ) -> tuple[MemoryTrackerModel, MemoryTrackerProcessor]:
        checkpoint.require_model_type(backend.model_types)
        model: MemoryTrackerModel
        processor: MemoryTrackerProcessor
        # The model is built without memory on the meta device; the weights it keeps are assigned below and the
        # modules the parts replace are never materialized.
        match backend:
            case TrackerBackend.SAM2:
                sam2_config: Sam2VideoConfig = Sam2VideoConfig.from_pretrained(**checkpoint.keywords)
                with torch.device("meta"):
                    model = Sam2VideoModel(sam2_config)
                processor = checkpoint.load_processor(Sam2VideoProcessor)
            case TrackerBackend.SAM3:
                sam3_config: Sam3TrackerVideoConfig = Sam3TrackerVideoConfig.from_pretrained(**checkpoint.keywords)
                with torch.device("meta"):
                    model = Sam3TrackerVideoModel(sam3_config)
                processor = checkpoint.load_processor(Sam3TrackerVideoProcessor)
            case TrackerBackend.EDGETAM:
                edgetam_config: EdgeTamVideoConfig = EdgeTamVideoConfig.from_pretrained(**checkpoint.keywords)
                with torch.device("meta"):
                    model = EdgeTamVideoModel(edgetam_config)
                processor = checkpoint.load_processor(Sam2VideoProcessor)
        parts.install(model)
        ExportedModelWeights.load(model, Path(checkpoint.location), cls.REMOVED_MODULES)
        return model, processor
