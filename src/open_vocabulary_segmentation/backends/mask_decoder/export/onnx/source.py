from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from PIL import Image
from transformers import ProcessorMixin

from .....object_prompt import ObjectPrompt
from .....promptable import EncodedImage
from ....parts import SegmenterModule
from ...parts import MaskDecoderParts
from ...segmenter import MaskDecoderSegmenter
from ..manifest import PromptableExportManifest


@dataclass(frozen=True, kw_only=True, eq=False)
class PromptableOnnxSource(OnnxCheckpointSource[PromptableExportManifest]):
    """
    What is exported of a loaded SAM-family checkpoint: its image encoder, its one-mask and three-mask decoders, and
    its processor.

    The image encoder is traced on a mini-batch of two images, the decoders on two prompts of two points each, whose
    inputs the segmenter builds itself.

    Attributes
    ----------
    segmenter : MaskDecoderSegmenter[ProcessorMixin]
        Segmenter running ``modules`` in float32 on the CPU.
    modules : MaskDecoderParts[SegmenterModule]
        Modules to export.
    """

    IMAGE_SIZES: ClassVar[Sequence[tuple[int, int]]] = ((64, 48), (48, 64))

    segmenter: MaskDecoderSegmenter[ProcessorMixin]
    modules: MaskDecoderParts[SegmenterModule]

    @override
    def models(self) -> dict[str, OnnxModelSource]:
        """
        Image encoder and mask decoders with their example inputs.

        Returns
        -------
        dict[str, OnnxModelSource]
            Models by their field of ``PromptableExportManifest``.
        """
        encoding: EncodedImage = self.segmenter.encode_images([Image.new("RGB", size) for size in self.IMAGE_SIZES])[0]
        input_size: int = encoding.placement.input_size
        decoder_inputs: dict[str, torch.Tensor] = self.segmenter.decoder_inputs(
            encoding,
            [
                ObjectPrompt.from_coordinates(positive_points=[(10.0, 12.0)], negative_points=[(30.0, 20.0)]),
                ObjectPrompt.from_coordinates(positive_points=[(20.0, 30.0)], negative_points=[(5.0, 40.0)]),
            ],
        )
        return {
            "image_encoder": self.modules.image_encoder.onnx_source(
                {"pixel_values": torch.zeros(len(self.IMAGE_SIZES), 3, input_size, input_size)}, is_batched=True
            ),
            "single_mask_decoder": self.modules.single_mask_decoder.onnx_source(decoder_inputs, is_batched=False),
            "multi_mask_decoder": self.modules.multi_mask_decoder.onnx_source(decoder_inputs, is_batched=False),
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        """
        Save the processor.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        runtime : RuntimeKind
            Runtime the models were exported for.
        model_names : Mapping[str, str]
            Name to record of every model, by role.
        """
        self.segmenter.processor.save_pretrained(str(directory))

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> PromptableExportManifest:
        """
        Record the backend, the checkpoint and the models.

        Parameters
        ----------
        runtime : RuntimeKind
            Runtime the models were exported for.
        model_names : Mapping[str, str]
            Name to record of every model, by role.

        Returns
        -------
        PromptableExportManifest
            Manifest of the export.
        """
        return PromptableExportManifest(
            backend=self.segmenter.BACKEND,
            source_weights_path=self.segmenter.weights_name,
            runtime=runtime,
            image_encoder=model_names["image_encoder"],
            single_mask_decoder=model_names["single_mask_decoder"],
            multi_mask_decoder=model_names["multi_mask_decoder"],
        )
