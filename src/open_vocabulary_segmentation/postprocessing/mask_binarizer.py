from typing import ClassVar

import numpy as np
import torch
from array_type import BoolArray
from image_tools import ImageSize
from torch.nn import functional


class MaskBinarizer:
    """
    Turns masks predicted at model resolution into binary masks of the image.

    Upscaled values take 32 bits per pixel on the device of the model, a binary mask 8 on the host, so
    ``CHUNK_SIZE`` masks are upscaled at a time: the peak memory beyond the result does not grow with the mask count.
    """

    CHUNK_SIZE: ClassVar[int] = 8

    @classmethod
    def upscaled(cls, values: torch.Tensor, image_size: ImageSize, threshold: float) -> BoolArray:
        """
        Upscale masks bilinearly to the image and binarize them.

        Parameters
        ----------
        values : torch.Tensor
            Logits or probabilities of each mask covering the whole image, shape (N, h, w), on any device.
        image_size : ImageSize
            Size of the image.
        threshold : float
            Pixels above this value, on the scale of ``values``, belong to the mask.

        Returns
        -------
        BoolArray
            Binary masks, shape (N, H, W).
        """
        masks: BoolArray = np.empty((len(values), image_size.height, image_size.width), dtype=np.bool_)
        for start in range(0, len(values), cls.CHUNK_SIZE):
            chunk: torch.Tensor = functional.interpolate(
                values[start : start + cls.CHUNK_SIZE, None].float(),
                size=(image_size.height, image_size.width),
                mode="bilinear",
                align_corners=False,
            )
            masks[start : start + cls.CHUNK_SIZE] = (chunk[:, 0] > threshold).cpu().numpy()
        return masks
