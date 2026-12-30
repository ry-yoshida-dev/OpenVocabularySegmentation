from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class FrameFeatures:
    """
    Feature pyramid of one frame.

    Attributes
    ----------
    fine : torch.Tensor
        Features at four times the resolution of ``embedding``, shape (1, C, 4H, 4W).
    middle : torch.Tensor
        Features at twice the resolution of ``embedding``, shape (1, C', 2H, 2W).
    embedding : torch.Tensor
        Features at the resolution of the backbone, shape (1, C, H, W).
    position : torch.Tensor
        Position code of ``embedding``, of its shape.
    """

    fine: torch.Tensor
    middle: torch.Tensor
    embedding: torch.Tensor
    position: torch.Tensor
