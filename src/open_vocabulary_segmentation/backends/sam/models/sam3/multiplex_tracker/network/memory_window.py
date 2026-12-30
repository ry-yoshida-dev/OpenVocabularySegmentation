from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class MemoryWindow:
    """
    What a bucket remembers of the frames a frame attends to.

    Attributes
    ----------
    mask_memories : Sequence[torch.Tensor]
        Mask memory of each frame that has one, shape (1, C, H, W) each.
    image_features : Sequence[torch.Tensor]
        Image features of the same frames, shape (1, C, H, W) each.
    age_codes : Sequence[int]
        Which of the age codes of the model stands for the age of each of these frames.
    pointers : Sequence[torch.Tensor]
        Object pointers of every slot on each frame, shape (M, C) each.
    pointer_distances : Sequence[int]
        Number of frames between the frame and each frame of ``pointers``.
    pointer_distance_limit : int
        Distance the model takes for 1.
    """

    mask_memories: Sequence[torch.Tensor]
    image_features: Sequence[torch.Tensor]
    age_codes: Sequence[int]
    pointers: Sequence[torch.Tensor]
    pointer_distances: Sequence[int]
    pointer_distance_limit: int
