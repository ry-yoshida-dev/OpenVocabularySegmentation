from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class ObjectMasks:
    """
    Masks predicted on one frame, with what is remembered of each object besides its mask.

    Attributes
    ----------
    mask_logits : torch.Tensor
        Mask of each object over the whole frame, shape (N, h, w).
    presence_logits : torch.Tensor
        Logit of each object being visible, shape (N,).
    pointers : torch.Tensor
        Object pointer of each object, shape (N, C).
    """

    mask_logits: torch.Tensor
    presence_logits: torch.Tensor
    pointers: torch.Tensor

    @property
    def is_present(self) -> torch.Tensor:
        """
        Whether each object is visible.

        Returns
        -------
        torch.Tensor
            True for the visible objects, shape (N,).
        """
        return self.presence_logits > 0
