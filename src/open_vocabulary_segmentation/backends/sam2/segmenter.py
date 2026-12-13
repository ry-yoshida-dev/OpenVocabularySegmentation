from collections.abc import Sequence
from typing import ClassVar

import torch
from PIL import Image
from transformers import BatchEncoding, Sam2Model, Sam2Processor, Sam3TrackerProcessor

from ...options import PromptableBackend
from ...promptable import ModelFrame, PromptableSegmenterSettings
from ..mask_decoder import MaskDecoderModules, MaskDecoderSegmenter, MaskDecoderTowers, PreprocessedImages
from .image_encoder import Sam2FamilyModel, Sam2ImageEncoder
from .mask_decoder_graph import Sam2MaskDecoderGraph
from .processor import Sam2FamilyProcessor


class Sam2PromptableSegmenter(MaskDecoderSegmenter):
    """
    SAM 2 / SAM 2.1 backed by ``transformers.Sam2Model``.

    SAM 2 stretches the image over its square input, and its image embedding is multi-scale: the decoder reads the
    high-resolution features next to the main embedding. The published checkpoints are video checkpoints
    (``sam2_video``) whose image part is loaded. Subclasses with the same processor and decoder interface load
    another model through ``_load_model`` and their processor through ``load_processor``.
    """

    BACKEND: ClassVar[PromptableBackend] = PromptableBackend.SAM2
    IS_BOX_PADDED: ClassVar[bool] = True

    def __init__(self, settings: PromptableSegmenterSettings, towers: MaskDecoderTowers | None = None) -> None:
        """
        Check the checkpoint, then load the processor and the model or take towers run by another runtime.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            Checkpoint, batching, device and precision.
        towers : MaskDecoderTowers | None
            Graphs to run; None runs the checkpoint with PyTorch.
        """
        super().__init__(settings, towers)
        self._processor: Sam2FamilyProcessor = self.load_processor(settings.weights_path)

    @classmethod
    def load_processor(cls, weights_path: str) -> Sam2Processor | Sam3TrackerProcessor:
        return Sam2Processor.from_pretrained(weights_path)

    @classmethod
    def load_modules(cls, weights_path: str) -> MaskDecoderModules:
        model: Sam2FamilyModel = cls._load_model(weights_path)
        return MaskDecoderModules(
            image_encoder=Sam2ImageEncoder(model),
            single_mask_decoder=Sam2MaskDecoderGraph(model, is_multimask=False),
            multi_mask_decoder=Sam2MaskDecoderGraph(model, is_multimask=True),
        )

    @classmethod
    def _load_model(cls, weights_path: str) -> Sam2FamilyModel:
        """
        Load the image model of the checkpoint.

        Parameters
        ----------
        weights_path : str
            Hugging Face Hub model id or local checkpoint directory.

        Returns
        -------
        Sam2FamilyModel
            Model with SAM 2's image embedding and mask decoder interface.
        """
        return Sam2Model.from_pretrained(weights_path)

    def _preprocess(self, images: Sequence[Image.Image]) -> PreprocessedImages:
        inputs: BatchEncoding = self._processor(images=list(images), return_tensors="pt")
        return PreprocessedImages.stretched(inputs["pixel_values"], inputs["original_sizes"])

    def _upscale(self, low_resolution_logits: torch.Tensor, frame: ModelFrame) -> torch.Tensor:
        upscaled: list[torch.Tensor] = self._processor.post_process_masks(
            [low_resolution_logits[:, None]], [[frame.image_size.height, frame.image_size.width]], binarize=False
        )
        return upscaled[0][:, 0].float()
