from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import ModelRuntime, TorchDevicePlacement
from model_downloader import ModelDownloader
from transformers import Sam3VideoConfig, Sam3VideoModel, Sam3VideoProcessor

from ......loading.checkpoint import Checkpoint
from ......video.concept_tracking import ConceptTrackerSettings
from .....model_weights_serializer import ModelWeightsSerializer
from ....memory_tracker.parts import MemoryTrackerParts
from ..concept_tracker import Sam3ConceptTracker
from ..parts import Sam3ConceptParts, Sam3VideoParts
from ..prompt_encoder import PromptEncoder
from ..weights import SAM3_WEIGHTS
from .models import ExportedConceptTrackerModels


class ConceptTrackerExportLoader:
    """
    Creates the SAM 3 video concept tracker of an export directory, its parts run by ONNX Runtime or by a Triton
    server.

    The model is rebuilt from the configuration and the remaining weights the export saved, without the weights of the
    exported modules.
    """

    REMOVED_MODULES: ClassVar[Sequence[str]] = ("tracker_neck",)

    @classmethod
    def load(
        cls, settings: ConceptTrackerSettings, model_downloader: ModelDownloader | None = None
    ) -> Sam3ConceptTracker:
        """
        Load the concept tracker of an export directory.

        Parameters
        ----------
        settings : ConceptTrackerSettings
            Export directory as ``weights.name``, with the ``execution.runtime`` the export was made for. Its
            device and precision also run the rest of the model.
        model_downloader : ModelDownloader | None
            Downloader whose use policy is checked for the weights the export was made from; None checks no use.

        Returns
        -------
        Sam3ConceptTracker
            Concept tracker on the exported parts.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If the export was made for another runtime.
        """
        directory: Path = Path(settings.weights.name)
        exported_models: ExportedConceptTrackerModels = ExportedConceptTrackerModels.read(directory)
        opened: dict[str, ModelRuntime] = exported_models.open_models(settings.execution, directory)
        parts: Sam3VideoParts[ModelRuntime] = Sam3VideoParts(
            concept=Sam3ConceptParts(
                vision=opened["vision"],
                text=opened["text"],
                geometry=opened["geometry"],
                detector=opened["detector"],
            ),
            tracker=MemoryTrackerParts(
                vision=None,
                single_mask_decoder=opened["single_mask_decoder"],
                multi_mask_decoder=opened["multi_mask_decoder"],
                memory_attention=opened["memory_attention"],
                memory_encoder=opened["memory_encoder"],
            ),
        )
        checkpoint: Checkpoint = Checkpoint.of_export(
            SAM3_WEIGHTS, settings.weights, exported_models.source_weights_path, model_downloader
        )
        device_placement: TorchDevicePlacement = TorchDevicePlacement(
            settings.execution.device, settings.execution.precision
        )
        model, processor = cls._rebuild(checkpoint, parts)
        device_placement.prepare_model(model)
        return Sam3ConceptTracker(
            settings=settings,
            license=checkpoint.license,
            model=model,
            processor=processor,
            device_placement=device_placement,
            prompt_encoder=PromptEncoder(parts.concept, processor),
        )

    @classmethod
    def _rebuild(
        cls, checkpoint: Checkpoint, parts: Sam3VideoParts[ModelRuntime]
    ) -> tuple[Sam3VideoModel, Sam3VideoProcessor]:
        checkpoint.require_model_type(Sam3ConceptTracker.MODEL_TYPES)
        config: Sam3VideoConfig = Sam3VideoConfig.from_pretrained(**checkpoint.keywords)
        # The model is built without memory on the meta device; the weights it keeps are assigned below and the
        # modules the parts replace are never materialized.
        with torch.device("meta"):
            model: Sam3VideoModel = Sam3VideoModel(config)
        processor: Sam3VideoProcessor = checkpoint.load_processor(Sam3VideoProcessor)
        parts.install(model)
        ModelWeightsSerializer.load(model, Path(checkpoint.location), cls.REMOVED_MODULES)
        return model, processor
