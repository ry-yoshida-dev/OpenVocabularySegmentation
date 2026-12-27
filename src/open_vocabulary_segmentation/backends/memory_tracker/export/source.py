from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import override

from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind

from ....video.object_tracking import ObjectTrackerSettings
from ...tracker_export import RecordedGraphs
from ..model_types import MemoryTrackerModel, MemoryTrackerProcessor
from ..tracker import MemoryObjectTracker
from .manifest import TrackerExportManifest


@dataclass(frozen=True, eq=False)
class TrackerExportSource(OnnxCheckpointSource[TrackerExportManifest]):
    """
    The recorded graphs of a video model as ``OnnxCheckpointExporter`` exports them, with the processor, the rest of
    the model and the manifest.

    Attributes
    ----------
    settings : ObjectTrackerSettings
        Settings of the checkpoint.
    model : MemoryTrackerModel
        Video model that ran the recorded graphs.
    processor : MemoryTrackerProcessor
        Processor of the checkpoint.
    recorded : RecordedGraphs
        Graphs of the model after the example run.
    """

    settings: ObjectTrackerSettings
    model: MemoryTrackerModel
    processor: MemoryTrackerProcessor
    recorded: RecordedGraphs

    @override
    def models(self) -> Mapping[str, OnnxModelSource]:
        return self.recorded.models()

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        self.processor.save_pretrained(str(directory))
        MemoryObjectTracker.save_exported(self.model, directory)

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> TrackerExportManifest:
        return TrackerExportManifest(source_weights_path=self.settings.weights_path, runtime=runtime, **model_names)
