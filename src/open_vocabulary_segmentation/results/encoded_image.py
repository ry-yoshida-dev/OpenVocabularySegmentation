from dataclasses import dataclass

import torch
from image_tools import ImageSize

from ..backends import PromptableBackend
from ..preprocessing import ModelInputPlacement


@dataclass(frozen=True, eq=False)
class EncodedImage:
    """
    Image embedding computed once by a promptable segmenter and reused for any number of prompts.

    Encoding is the expensive step of SAM-family models; prompting an encoded image only runs the light prompt
    encoder and mask decoder, which makes click-by-click refinement interactive. An encoding is only valid for the
    segmenter (checkpoint) that produced it.

    Attributes
    ----------
    features : tuple[torch.Tensor, ...]
        Image features, each with batch size 1, where the image encoder left them, on its ``tensor_device``: in the
        precision of the model on its device with PyTorch, float32 on the GPU with ONNX Runtime on CUDA or TensorRT,
        and float32 on the CPU with ONNX Runtime otherwise or Triton; one tensor for SAM and Florence-2, the multi-scale
        features for SAM 2 and SAM 3.
    placement : ModelInputPlacement
        Placement of the image inside the model input.
    backend : PromptableBackend
        Family of the segmenter that encoded the image.
    weights_name : str
        Name of the weights that encoded the image.

    Raises
    ------
    ValueError
        If there is no feature tensor or a tensor has a batch size other than 1.
    """

    features: tuple[torch.Tensor, ...]
    placement: ModelInputPlacement
    backend: PromptableBackend
    weights_name: str

    def __post_init__(self) -> None:
        if not self.features:
            raise ValueError("an encoded image needs at least one feature tensor.")
        if any(feature.shape[0] != 1 for feature in self.features):
            raise ValueError(f"features must have batch size 1. got {[tuple(f.shape) for f in self.features]}")

    @property
    def image_size(self) -> ImageSize:
        """
        Size of the encoded source image.

        Returns
        -------
        ImageSize
            Width and height of the source image.
        """
        return self.placement.image_size
