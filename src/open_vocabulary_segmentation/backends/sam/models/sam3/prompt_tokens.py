from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class PromptTokens:
    """
    Prompt tokens the SAM 3 detector reads: the text of a query, the boxes of a visual reference or of exemplars, or
    several of them joined into one row.

    Attributes
    ----------
    features : torch.Tensor
        Token features, shape (T, D). Boxes give one token each plus the CLS token of the geometry encoder.
    attention_mask : torch.Tensor
        ``1`` for valid tokens, shape (T,).

    Raises
    ------
    ValueError
        If the shapes disagree.
    """

    features: torch.Tensor
    attention_mask: torch.Tensor

    def __post_init__(self) -> None:
        if self.features.ndim != 2:
            raise ValueError(f"features must have shape (T, D). got {tuple(self.features.shape)}")
        if tuple(self.attention_mask.shape) != (self.features.shape[0],):
            raise ValueError(
                f"attention_mask must have shape ({self.features.shape[0]},). got {tuple(self.attention_mask.shape)}"
            )

    @staticmethod
    def joined(parts: Sequence["PromptTokens"]) -> "PromptTokens":
        """
        Put the tokens of several prompts one after another.

        Parameters
        ----------
        parts : Sequence[PromptTokens]
            Tokens to join, at least one.

        Returns
        -------
        PromptTokens
            Tokens in order, with the mask on the device of the first mask.
        """
        device: torch.device = parts[0].attention_mask.device
        return PromptTokens(
            features=torch.cat([part.features for part in parts]),
            attention_mask=torch.cat([part.attention_mask.to(device) for part in parts]),
        )
