from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class GivenMask:
    """
    Mask prompt of one object, with what the model made of it.

    Attributes
    ----------
    mask : torch.Tensor
        Whether the object covers each pixel of the frame, shape (H, W), on the CPU.
    presence_logit : torch.Tensor
        Logit of the object being visible, shape (1,).
    pointer : torch.Tensor
        Object pointer, shape (1, C).
    """

    mask: torch.Tensor
    presence_logit: torch.Tensor
    pointer: torch.Tensor

    def is_separate_from(self, other: "GivenMask", overlap_limit: float) -> bool:
        """
        Whether the objects of two masks can share a bucket.

        Parameters
        ----------
        other : GivenMask
            Mask of another object on the same frame.
        overlap_limit : float
            Largest share of the smaller mask that lies in the other one.

        Returns
        -------
        bool
            True if the masks overlap no more than that.
        """
        shared_count: int = int((self.mask & other.mask).sum())
        return shared_count <= overlap_limit * min(int(self.mask.sum()), int(other.mask.sum()))
