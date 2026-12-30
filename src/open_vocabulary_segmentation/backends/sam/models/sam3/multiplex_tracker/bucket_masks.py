from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import torch


@dataclass(frozen=True, eq=False)
class BucketMasks:
    """
    Masks of the objects of a bucket on one frame.

    Attributes
    ----------
    object_ids : Sequence[int]
        Objects the bucket held on the frame.
    mask_logits : torch.Tensor
        Mask of each of these objects, shape (N, h, w).
    presence_logits : torch.Tensor
        Logit of each of these objects being visible, shape (N,).
    """

    object_ids: Sequence[int]
    mask_logits: torch.Tensor
    presence_logits: torch.Tensor

    def select(self, object_ids: Sequence[int]) -> Self:
        """
        Keep some of the objects.

        Parameters
        ----------
        object_ids : Sequence[int]
            Objects among those of the frame.

        Returns
        -------
        Self
            Masks of these objects, in their order.
        """
        indices: list[int] = [list(self.object_ids).index(object_id) for object_id in object_ids]
        return type(self)(
            object_ids=tuple(object_ids),
            mask_logits=self.mask_logits[indices],
            presence_logits=self.presence_logits[indices],
        )
