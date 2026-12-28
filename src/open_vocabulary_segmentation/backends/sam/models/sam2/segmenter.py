from collections.abc import Callable, Sequence
from typing import ClassVar, cast

import torch
from image_tools import ImageSize
from PIL import Image
from transformers import BatchEncoding, Sam2Model, Sam2Processor, Sam3TrackerProcessor

from .....backends import PromptableBackend
from .....loading.checkpoint import Checkpoint
from .....preprocessing import ModelInputPlacement
from ...mask_decoder import MaskDecoderParts, MaskDecoderSegmenter
from ...parts import SegmenterModule
from .image_encoder import Sam2FamilyModel, Sam2ImageEncoder
from .mask_decoder import Sam2MaskDecoderModule

type Sam2FamilyProcessor = Sam2Processor | Sam3TrackerProcessor


class Sam2PromptableSegmenter(MaskDecoderSegmenter[Sam2FamilyProcessor]):
    """
    SAM 2 / SAM 2.1 backed by ``transformers.Sam2Model``.

    SAM 2 stretches the image over its square input, and its image embedding is multi-scale: the decoder reads the
    high-resolution features next to the main embedding. The published checkpoints are video checkpoints
    (``sam2_video``) whose image part is loaded. Subclasses with the same processor and decoder interface load
    another model through ``_load_model`` and their processor through ``load_processor``.
    """

    BACKEND: ClassVar[PromptableBackend] = PromptableBackend.SAM2
    IS_BOX_PADDED: ClassVar[bool] = True

    @classmethod
    def load_processor(cls, checkpoint: Checkpoint) -> Sam2FamilyProcessor:
        return checkpoint.load_processor(Sam2Processor)

    @classmethod
    def load_modules(cls, checkpoint: Checkpoint) -> MaskDecoderParts[SegmenterModule]:
        checkpoint.require_model_type(cls.BACKEND.model_types)
        model: Sam2FamilyModel = cls._load_model(checkpoint)
        return MaskDecoderParts(
            image_encoder=Sam2ImageEncoder(model),
            single_mask_decoder=Sam2MaskDecoderModule(model, is_multimask=False),
            multi_mask_decoder=Sam2MaskDecoderModule(model, is_multimask=True),
        )

    @classmethod
    def _load_model(cls, checkpoint: Checkpoint) -> Sam2FamilyModel:
        """
        Load the image model of the checkpoint.

        Parameters
        ----------
        checkpoint : Checkpoint
            Checkpoint to load.

        Returns
        -------
        Sam2FamilyModel
            Model with SAM 2's image embedding and mask decoder interface.
        """
        return checkpoint.load_model(Sam2Model)

    def _preprocess(self, images: Sequence[Image.Image]) -> tuple[torch.Tensor, list[ModelInputPlacement]]:
        inputs: BatchEncoding = self.processor(images=list(images), return_tensors="pt")
        pixel_values: torch.Tensor = inputs["pixel_values"]
        input_size: int = int(pixel_values.shape[-1])
        return pixel_values, [
            ModelInputPlacement.stretched(ImageSize.from_image(image), input_size) for image in images
        ]

    def _upscale(self, low_resolution_logits: torch.Tensor, placement: ModelInputPlacement) -> torch.Tensor:
        post_process = cast(Callable[..., list[torch.Tensor]], self.processor.post_process_masks)
        upscaled: list[torch.Tensor] = post_process(
            [low_resolution_logits[:, None]],
            [[placement.image_size.height, placement.image_size.width]],
            binarize=False,
        )
        return upscaled[0][:, 0].float()
