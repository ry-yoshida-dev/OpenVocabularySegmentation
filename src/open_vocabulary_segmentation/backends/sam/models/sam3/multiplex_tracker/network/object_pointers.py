import torch
from transformers.models.sam3_tracker.modeling_sam3_tracker import Sam3TrackerFeedForward


class ObjectPointers(torch.nn.Module):
    """
    Projects the token a mask was decoded from into the object pointer the memory keeps.

    Attributes
    ----------
    propagated : Sam3TrackerFeedForward
        Projection of the tokens of tracked masks.
    prompted : Sam3TrackerFeedForward
        Projection of the tokens of prompted masks.
    absent : torch.nn.Linear
        Projection turning a pointer into that of an object which is not visible.
    """

    def __init__(self, hidden_size: int) -> None:
        """
        Parameters
        ----------
        hidden_size : int
            Size of the tokens and pointers.
        """
        super().__init__()
        self.propagated: Sam3TrackerFeedForward = Sam3TrackerFeedForward(hidden_size, hidden_size, hidden_size, 3)
        self.prompted: Sam3TrackerFeedForward = Sam3TrackerFeedForward(hidden_size, hidden_size, hidden_size, 3)
        self.absent: torch.nn.Linear = torch.nn.Linear(hidden_size, hidden_size)

    def of_propagated(self, tokens: torch.Tensor, is_present: torch.Tensor) -> torch.Tensor:
        """
        Project the tokens of tracked masks.

        Parameters
        ----------
        tokens : torch.Tensor
            Token of each mask, shape (N, C).
        is_present : torch.Tensor
            Whether each object is visible, shape (N,).

        Returns
        -------
        torch.Tensor
            Pointers, shape (N, C).
        """
        return self.mark_absent(self.propagated(tokens), is_present)

    def of_prompted(self, tokens: torch.Tensor, is_present: torch.Tensor) -> torch.Tensor:
        """
        Project the tokens of prompted masks.

        Parameters
        ----------
        tokens : torch.Tensor
            Token of each mask, shape (N, C).
        is_present : torch.Tensor
            Whether each object is visible, shape (N,).

        Returns
        -------
        torch.Tensor
            Pointers, shape (N, C).
        """
        return self.mark_absent(self.prompted(tokens), is_present)

    def mark_absent(self, pointers: torch.Tensor, is_present: torch.Tensor) -> torch.Tensor:
        """
        Turn the pointers of absent objects into those of objects which are not visible.

        Parameters
        ----------
        pointers : torch.Tensor
            Object pointers, shape (N, C).
        is_present : torch.Tensor
            Whether each object is visible, shape (N,).

        Returns
        -------
        torch.Tensor
            Pointers, shape (N, C).
        """
        return torch.where(is_present[:, None], pointers, self.absent(pointers))
