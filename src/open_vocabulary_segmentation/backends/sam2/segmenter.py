from collections.abc import Sequence
from typing import ClassVar

import torch
from model_loader.transformers import TransformersLoader
from PIL import Image
from transformers import BatchEncoding, Sam2Model, Sam2Processor

from ...options import PromptableBackend
from ...promptable import ModelFrame
from ..mask_decoder import MaskDecoderModules, MaskDecoderSegmenter, PreprocessedImages
from .image_encoder import Sam2FamilyModel, Sam2ImageEncoder
from .mask_decoder_graph import Sam2MaskDecoderGraph
from .processor import Sam2FamilyProcessor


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
    def load_processor(cls, loader: TransformersLoader) -> Sam2FamilyProcessor:
        return Sam2Processor.from_pretrained(**loader.keywords)

    @classmethod
    def load_modules(cls, loader: TransformersLoader) -> MaskDecoderModules:
        model: Sam2FamilyModel = cls._load_model(loader)
        return MaskDecoderModules(
            image_encoder=Sam2ImageEncoder(model),
            single_mask_decoder=Sam2MaskDecoderGraph(model, is_multimask=False),
            multi_mask_decoder=Sam2MaskDecoderGraph(model, is_multimask=True),
        )

    @classmethod
    def _load_model(cls, loader: TransformersLoader) -> Sam2FamilyModel:
        """
        Load the image model of the checkpoint.

        Parameters
        ----------
        loader : TransformersLoader
            Loader of the checkpoint.

        Returns
        -------
        Sam2FamilyModel
            Model with SAM 2's image embedding and mask decoder interface.
        """
        return loader.load_model(Sam2Model)

    def _preprocess(self, images: Sequence[Image.Image]) -> PreprocessedImages:
        inputs: BatchEncoding = self._processor(images=list(images), return_tensors="pt")
        return PreprocessedImages.stretched(inputs["pixel_values"], inputs["original_sizes"])

    def _upscale(self, low_resolution_logits: torch.Tensor, frame: ModelFrame) -> torch.Tensor:
        upscaled: list[torch.Tensor] = self._processor.post_process_masks(
            [low_resolution_logits[:, None]], [[frame.image_size.height, frame.image_size.width]], binarize=False
        )
        return upscaled[0][:, 0].float()
