from collections.abc import Sequence
from typing import ClassVar

import torch
from open_vocabulary_detector import ImageSize
from PIL import Image
from transformers import BatchEncoding, SamModel, SamProcessor

from ...options import PromptableBackend
from ...promptable import ModelFrame, PromptableSegmenterSettings
from ..mask_decoder import MaskDecoderModules, MaskDecoderSegmenter, MaskDecoderTowers, PreprocessedImages
from .image_encoder import SamImageEncoder
from .mask_decoder_graph import SamMaskDecoderGraph


class SamPromptableSegmenter(MaskDecoderSegmenter):
    """
    Segment Anything backed by ``transformers.SamModel``.

    SAM resizes the longest image side to the model input size and pads the rest, so prompts are scaled by the
    resize factor and masks are cropped back from the padded frame. The image embedding is a single tensor.
    """

    BACKEND: ClassVar[PromptableBackend] = PromptableBackend.SAM
    IS_BOX_PADDED: ClassVar[bool] = False

    def __init__(self, settings: PromptableSegmenterSettings, towers: MaskDecoderTowers | None = None) -> None:
        """
        Check the checkpoint, then load the processor and the model or take towers run by another runtime.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            SAM checkpoint, batching, device and precision.
        towers : MaskDecoderTowers | None
            Graphs to run; None runs the checkpoint with PyTorch.
        """
        super().__init__(settings, towers)
        self._processor: SamProcessor = self.load_processor(settings.weights_path)

    @classmethod
    def load_processor(cls, weights_path: str) -> SamProcessor:
        return SamProcessor.from_pretrained(weights_path)

    @classmethod
    def load_modules(cls, weights_path: str) -> MaskDecoderModules:
        model: SamModel = SamModel.from_pretrained(weights_path)
        return MaskDecoderModules(
            image_encoder=SamImageEncoder(model),
            single_mask_decoder=SamMaskDecoderGraph(model, is_multimask=False),
            multi_mask_decoder=SamMaskDecoderGraph(model, is_multimask=True),
        )

    def _preprocess(self, images: Sequence[Image.Image]) -> PreprocessedImages:
        inputs: BatchEncoding = self._processor(images=list(images), images_kwargs={"return_tensors": "pt"})
        pixel_values: torch.Tensor = inputs["pixel_values"]
        original_sizes: list[list[int]] = inputs["original_sizes"].tolist()
        reshaped_sizes: list[list[int]] = inputs["reshaped_input_sizes"].tolist()
        return PreprocessedImages(
            pixel_values=pixel_values,
            frames=tuple(
                ModelFrame(
                    image_size=ImageSize(width=original[1], height=original[0]),
                    resized_size=ImageSize(width=reshaped[1], height=reshaped[0]),
                    input_size=int(pixel_values.shape[-1]),
                )
                for original, reshaped in zip(original_sizes, reshaped_sizes, strict=True)
            ),
        )

    def _upscale(self, low_resolution_logits: torch.Tensor, frame: ModelFrame) -> torch.Tensor:
        upscaled: list[torch.Tensor] = self._processor.post_process_masks(
            [low_resolution_logits[:, None]],
            [[frame.image_size.height, frame.image_size.width]],
            [[frame.resized_size.height, frame.resized_size.width]],
            binarize=False,
            pad_size={"height": frame.input_size, "width": frame.input_size},
        )
        return upscaled[0][:, 0].float()
