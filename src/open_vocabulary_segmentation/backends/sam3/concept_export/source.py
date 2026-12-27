from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from transformers import Sam3Processor

from ....settings import SegmenterSettings
from ..graphs import Sam3ConceptModules
from .manifest import ConceptExportManifest


@dataclass(frozen=True, kw_only=True, eq=False)
class ConceptExportSource(OnnxCheckpointSource[ConceptExportManifest]):
    """
    The graphs of SAM 3 concept segmentation as ``OnnxCheckpointExporter`` exports them, with their processor and
    manifest.

    Attributes
    ----------
    settings : SegmenterSettings
        Settings of the checkpoint.
    modules : Sam3ConceptModules
        Modules of the graphs.
    processor : Sam3Processor
        Processor of the checkpoint.
    vision_inputs, text_inputs, geometry_inputs, detector_inputs : Mapping[str, torch.Tensor]
        Tensors each graph is traced on, by name, at least its inputs.
    """

    VISION_ROLE: ClassVar[str] = "vision"
    TEXT_ROLE: ClassVar[str] = "text"
    GEOMETRY_ROLE: ClassVar[str] = "geometry"
    DETECTOR_ROLE: ClassVar[str] = "detector"

    settings: SegmenterSettings
    modules: Sam3ConceptModules
    processor: Sam3Processor
    vision_inputs: Mapping[str, torch.Tensor]
    text_inputs: Mapping[str, torch.Tensor]
    geometry_inputs: Mapping[str, torch.Tensor]
    detector_inputs: Mapping[str, torch.Tensor]

    @override
    def models(self) -> Mapping[str, OnnxModelSource]:
        return {
            self.VISION_ROLE: self.modules.vision.to_source(self.vision_inputs, is_batched=True),
            self.TEXT_ROLE: self.modules.text.to_source(self.text_inputs, is_batched=True),
            self.GEOMETRY_ROLE: self.modules.geometry.to_source(self.geometry_inputs, is_batched=False),
            self.DETECTOR_ROLE: self.modules.detector.to_source(self.detector_inputs, is_batched=False),
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        self.processor.save_pretrained(str(directory))

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> ConceptExportManifest:
        return ConceptExportManifest(
            source_weights_path=self.settings.weights_path,
            runtime=runtime,
            vision=model_names[self.VISION_ROLE],
            text=model_names[self.TEXT_ROLE],
            geometry=model_names[self.GEOMETRY_ROLE],
            detector=model_names[self.DETECTOR_ROLE],
        )
