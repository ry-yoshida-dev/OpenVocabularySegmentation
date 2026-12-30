from dataclasses import dataclass

import torch

from .bucket_masks import BucketMasks


@dataclass(frozen=True, eq=False)
class RememberedFrame:
    """
    What a bucket keeps of one frame.

    Attributes
    ----------
    masks : BucketMasks
        Masks of the objects the bucket held on the frame.
    pointers : torch.Tensor
        Object pointer of every slot, zeros for the empty ones, shape (M, C).
    image_embedding : torch.Tensor
        Image features of the frame, shape (1, C, H, W); the buckets share one tensor.
    mask_memory : torch.Tensor | None
        Encoded masks of the frame, shape (1, C, H, W); None if they were encoded with other objects.
    """

    masks: BucketMasks
    pointers: torch.Tensor
    image_embedding: torch.Tensor
    mask_memory: torch.Tensor | None
