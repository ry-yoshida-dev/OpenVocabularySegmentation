from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch
from open_vocabulary_detector import Prompt
from transformers.modeling_outputs import BaseModelOutputWithPooling

from .prompt_tokens import PromptTokens


@dataclass(frozen=True, eq=False)
class PromptEncoding:
    """
    Prompt features of every query of one ``Prompt``, reused for every image batch segmented with it.

    SAM 3 encodes a query independently of the segmented image, so the encoders run once per prompt instead of once
    per query and image. A row holds the text tokens of a query, followed by the geometry tokens of its reference
    boxes for a visual query; the geometry of the segmented image is put after it for the detector.

    Attributes
    ----------
    prompt : Prompt
        Prompt the encoding was built from.
    features : torch.Tensor
        Prompt features of every query, shape (Q, T, D).
    attention_mask : torch.Tensor
        Attention mask of every query, shape (Q, T).

    Raises
    ------
    ValueError
        If the rows do not match the queries of the prompt or the shapes disagree.
    """

    prompt: Prompt
    features: torch.Tensor
    attention_mask: torch.Tensor

    def __post_init__(self) -> None:
        query_count: int = len(self.prompt.queries)
        if self.features.ndim != 3 or self.features.shape[0] != query_count:
            raise ValueError(f"features must have shape ({query_count}, T, D). got {tuple(self.features.shape)}")
        if tuple(self.attention_mask.shape) != tuple(self.features.shape[:2]):
            raise ValueError(
                f"attention_mask must have shape {tuple(self.features.shape[:2])}. "
                + f"got {tuple(self.attention_mask.shape)}"
            )

    def row(self, query_id: int) -> PromptTokens:
        """
        Padded row of one query.

        Parameters
        ----------
        query_id : int
            Index of the query in ``prompt.queries``.

        Returns
        -------
        PromptTokens
            Tokens of the query, padded to the longest query.
        """
        return PromptTokens(features=self.features[query_id], attention_mask=self.attention_mask[query_id])

    @staticmethod
    def padded_rows(rows: Sequence[PromptTokens]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Stack prompt rows of different lengths, padding each with masked-out zeros to the longest.

        Parameters
        ----------
        rows : Sequence[PromptTokens]
            Tokens of each row, on one device.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Features, shape (N, T, D), and attention mask as ``long``, shape (N, T).

        Raises
        ------
        ValueError
            If ``rows`` is empty.
        """
        if not rows:
            raise ValueError("rows must contain at least one row.")
        token_count: int = max(int(row.features.shape[0]) for row in rows)
        first_features: torch.Tensor = rows[0].features
        features: torch.Tensor = first_features.new_zeros((len(rows), token_count, int(first_features.shape[1])))
        attention_mask: torch.Tensor = torch.zeros(
            (len(rows), token_count), dtype=torch.long, device=first_features.device
        )
        for index, row in enumerate(rows):
            features[index, : row.features.shape[0]] = row.features
            attention_mask[index, : row.features.shape[0]] = row.attention_mask.long()
        return features, attention_mask

    def text_embeddings(self, query_id: int) -> BaseModelOutputWithPooling:
        """
        Features of one query, in the form ``Sam3Model`` reads ``text_embeds``.

        Parameters
        ----------
        query_id : int
            Index of the query in ``prompt.queries``.

        Returns
        -------
        BaseModelOutputWithPooling
            Output whose ``pooler_output`` holds the query features, shape (1, T, D).
        """
        return BaseModelOutputWithPooling(pooler_output=cast(torch.FloatTensor, self.features[query_id : query_id + 1]))

    def query_attention_mask(self, query_id: int) -> torch.Tensor:
        """
        Attention mask of one query.

        Parameters
        ----------
        query_id : int
            Index of the query in ``prompt.queries``.

        Returns
        -------
        torch.Tensor
            Attention mask, shape (1, T).
        """
        return self.attention_mask[query_id : query_id + 1]
