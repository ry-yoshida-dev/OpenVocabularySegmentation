from typing import ClassVar

import torch
from image_tools import ImageSize
from torch.nn import functional


class PromptMasks:
    """
    Turns the masks of prompted objects into the logits a bucket remembers.
    """

    COVERED_LOGIT: ClassVar[float] = 1024.0
    """Logit of the pixels of a mask prompt, and its negative of the other pixels."""
    OVERLAP_LOGIT: ClassVar[float] = -10.0
    """Largest logit a pixel keeps in the objects it does not belong to."""

    @classmethod
    def of_segmented(cls, mask_logits: torch.Tensor, image_size: ImageSize) -> torch.Tensor:
        """
        Smooth masks the model segmented by taking them to the resolution of the video and back, as Meta's code does.

        Parameters
        ----------
        mask_logits : torch.Tensor
            Mask of each object, shape (N, h, w).
        image_size : ImageSize
            Size of the frames.

        Returns
        -------
        torch.Tensor
            Mask of each object, shape (N, h, w).
        """
        upscaled: torch.Tensor = functional.interpolate(
            mask_logits[None].float(), size=(image_size.height, image_size.width), mode="bilinear", align_corners=False
        )
        return cls._reduce(upscaled[0], mask_logits.shape[-1])

    @classmethod
    def of_given(cls, masks: torch.Tensor, logit_size: int) -> torch.Tensor:
        """
        Turn mask prompts of one bucket into logits; pixels of several masks belong to none.

        Parameters
        ----------
        masks : torch.Tensor
            Whether each object covers each pixel of the frame, shape (N, H, W).
        logit_size : int
            Height and width of the logits.

        Returns
        -------
        torch.Tensor
            Mask of each object, shape (N, h, w).
        """
        is_own: torch.Tensor = masks & (masks.sum(dim=0) == 1)
        return cls._reduce(torch.where(is_own, cls.COVERED_LOGIT, -cls.COVERED_LOGIT), logit_size)

    @classmethod
    def separate(cls, mask_logits: torch.Tensor, model_size: int) -> torch.Tensor:
        """
        Upscale the masks of a bucket to the model input and give each pixel to one object.

        Parameters
        ----------
        mask_logits : torch.Tensor
            Mask of each object, shape (N, h, w).
        model_size : int
            Height and width of the model input.

        Returns
        -------
        torch.Tensor
            Mask of each object, shape (N, S, S).
        """
        upscaled: torch.Tensor = functional.interpolate(
            mask_logits[None].float(), size=(model_size, model_size), mode="bilinear", align_corners=False
        )[0]
        owners: torch.Tensor = upscaled.argmax(dim=0)
        is_owned: torch.Tensor = owners == torch.arange(len(upscaled), device=upscaled.device)[:, None, None]
        return torch.where(is_owned, upscaled, upscaled.clamp(max=cls.OVERLAP_LOGIT))

    @staticmethod
    def _reduce(mask_logits: torch.Tensor, size: int) -> torch.Tensor:
        return functional.interpolate(
            mask_logits[None], size=(size, size), mode="bilinear", align_corners=False, antialias=True
        )[0]
