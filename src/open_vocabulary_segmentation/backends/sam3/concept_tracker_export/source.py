from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import override

from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from transformers import Sam3VideoModel, Sam3VideoProcessor

from ....video.concept_tracking import ConceptTrackerSettings
from ...tracker_export import RecordedGraphs
from ..concept_tracker import Sam3ConceptTracker
from .manifest import ConceptTrackerExportManifest


@dataclass(frozen=True, eq=False)
class ConceptTrackerExportSource(OnnxCheckpointSource[ConceptTrackerExportManifest]):
    """
    The recorded graphs of a video model as ``OnnxCheckpointExporter`` exports them, with the processor, the rest of
    the model and the manifest.

    Attributes
    ----------
    settings : ConceptTrackerSettings
        Settings of the checkpoint.
    model : Sam3VideoModel
        Video model that ran the recorded graphs.
    processor : Sam3VideoProcessor
        Processor of the checkpoint.
    concept : RecordedGraphs
        Concept graphs after the example run.
    tracker : RecordedGraphs
        Tracker graphs after the example run, which never uses the one-mask head.
    """

    settings: ConceptTrackerSettings
    model: Sam3VideoModel
    processor: Sam3VideoProcessor
    concept: RecordedGraphs
    tracker: RecordedGraphs

    @override
    def models(self) -> Mapping[str, OnnxModelSource]:
        return {
            **self.concept.models(),
            **self.tracker.models({"single_mask_decoder": "multi_mask_decoder"}),
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        self.processor.save_pretrained(str(directory))
        Sam3ConceptTracker.save_exported(self.model, directory)

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> ConceptTrackerExportManifest:
        return ConceptTrackerExportManifest(
            source_weights_path=self.settings.weights_path, runtime=runtime, **model_names
        )
