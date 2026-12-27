from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind

from ....promptable import PromptableSegmenterSettings
from ..modules import MaskDecoderModules
from ..pretrained_processor import PretrainedProcessor
from .manifest import PromptableExportManifest


@dataclass(frozen=True, kw_only=True, eq=False)
class PromptableExportSource(OnnxCheckpointSource[PromptableExportManifest]):
    """
    The graphs of a SAM-family checkpoint as ``OnnxCheckpointExporter`` exports them, with their processor and
    manifest.

    Attributes
    ----------
    settings : PromptableSegmenterSettings
        Settings of the checkpoint.
    modules : MaskDecoderModules
        Modules of the graphs.
    processor : PretrainedProcessor
        Processor of the checkpoint.
    pixel_values : torch.Tensor
        Images the image encoder is traced on.
    decoder_inputs : Mapping[str, torch.Tensor]
        Inputs both mask decoders are traced on, by name.
    """

    IMAGE_ENCODER_ROLE: ClassVar[str] = "image_encoder"
    SINGLE_MASK_DECODER_ROLE: ClassVar[str] = "single_mask_decoder"
    MULTI_MASK_DECODER_ROLE: ClassVar[str] = "multi_mask_decoder"

    settings: PromptableSegmenterSettings
    modules: MaskDecoderModules
    processor: PretrainedProcessor
    pixel_values: torch.Tensor
    decoder_inputs: Mapping[str, torch.Tensor]

    @override
    def models(self) -> Mapping[str, OnnxModelSource]:
        return {
            self.IMAGE_ENCODER_ROLE: self.modules.image_encoder.to_source(
                {"pixel_values": self.pixel_values}, is_batched=True
            ),
            self.SINGLE_MASK_DECODER_ROLE: self.modules.single_mask_decoder.to_source(
                self.decoder_inputs, is_batched=False
            ),
            self.MULTI_MASK_DECODER_ROLE: self.modules.multi_mask_decoder.to_source(
                self.decoder_inputs, is_batched=False
            ),
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        self.processor.save_pretrained(str(directory))

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> PromptableExportManifest:
        return PromptableExportManifest(
            backend=self.settings.backend,
            source_weights_path=self.settings.weights_path,
            runtime=runtime,
            image_encoder=model_names[self.IMAGE_ENCODER_ROLE],
            single_mask_decoder=model_names[self.SINGLE_MASK_DECODER_ROLE],
            multi_mask_decoder=model_names[self.MULTI_MASK_DECODER_ROLE],
        )
