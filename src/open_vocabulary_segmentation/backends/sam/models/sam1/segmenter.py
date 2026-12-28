from collections.abc import Sequence
from typing import ClassVar

import torch
from image_tools import ImageSize
from PIL import Image
from transformers import BatchEncoding, SamModel, SamProcessor

from .....backends import PromptableBackend
from .....loading.checkpoint import Checkpoint
from .....preprocessing import ModelInputPlacement
from ...mask_decoder import MaskDecoderParts, MaskDecoderSegmenter
from ...parts import SegmenterModule
from .image_encoder import SamImageEncoder
from .mask_decoder import SamMaskDecoderModule


class SamPromptableSegmenter(MaskDecoderSegmenter[SamProcessor]):
    """
    Segment Anything backed by ``transformers.SamModel``.

    SAM resizes the longest image side to the model input size and pads the rest, so prompts are scaled by the
    resize factor and masks are cropped back from the padded frame. The image embedding is a single tensor.
    """

    BACKEND: ClassVar[PromptableBackend] = PromptableBackend.SAM
    IS_BOX_PADDED: ClassVar[bool] = False

    @classmethod
    def load_processor(cls, checkpoint: Checkpoint) -> SamProcessor:
        return checkpoint.load_processor(SamProcessor)

    @classmethod
    def load_modules(cls, checkpoint: Checkpoint) -> MaskDecoderParts[SegmenterModule]:
        checkpoint.require_model_type(cls.BACKEND.model_types)
        model: SamModel = checkpoint.load_model(SamModel)
        return MaskDecoderParts(
            image_encoder=SamImageEncoder(model),
            single_mask_decoder=SamMaskDecoderModule(model, is_multimask=False),
            multi_mask_decoder=SamMaskDecoderModule(model, is_multimask=True),
        )

    def _preprocess(self, images: Sequence[Image.Image]) -> tuple[torch.Tensor, list[ModelInputPlacement]]:
        inputs: BatchEncoding = self.processor(
            images=[self._with_visible_short_side(image) for image in images], images_kwargs={"return_tensors": "pt"}
        )
        pixel_values: torch.Tensor = inputs["pixel_values"]
        reshaped_sizes: list[list[int]] = inputs["reshaped_input_sizes"].tolist()
        return pixel_values, [
            ModelInputPlacement(
                image_size=ImageSize.from_image(image),
                resized_size=ImageSize(width=reshaped[1], height=reshaped[0]),
                input_size=int(pixel_values.shape[-1]),
            )
            for image, reshaped in zip(images, reshaped_sizes, strict=True)
        ]

    def _with_visible_short_side(self, image: Image.Image) -> Image.Image:
        # The processor rounds the short side of a very elongated image to no pixel at all and then fails.
        longest_edge: int = int(self.processor.image_processor.size["longest_edge"])
        if 2 * min(image.size) * longest_edge >= max(image.size):
            return image
        is_wide: bool = image.width > image.height
        return image.resize((longest_edge, 1) if is_wide else (1, longest_edge), Image.Resampling.BILINEAR)

    def _upscale(self, low_resolution_logits: torch.Tensor, placement: ModelInputPlacement) -> torch.Tensor:
        upscaled: list[torch.Tensor] = self.processor.post_process_masks(
            [low_resolution_logits[:, None]],
            [[placement.image_size.height, placement.image_size.width]],
            [[placement.resized_size.height, placement.resized_size.width]],
            binarize=False,
            pad_size={"height": placement.input_size, "width": placement.input_size},
        )
        return upscaled[0][:, 0].float()
