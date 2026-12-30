import math
from typing import ClassVar

import torch
from torch.nn import functional
from transformers.models.sam3_tracker_video.modeling_sam3_tracker_video import apply_rotary_pos_emb_2d


class RotaryAttention(torch.nn.Module):
    """
    Attention between projected tokens of square images, whose positions rotate the queries and keys.

    MPS keeps the scores of every query with every key, which take gigabytes for the memory of ten frames, so there the
    queries attend in blocks. The other devices have attention that does not store the scores.
    """

    HEAD_COUNT: ClassVar[int] = 8
    BASE_PERIOD: ClassVar[float] = 10000.0
    SCORE_LIMIT: ClassVar[int] = 2**26
    """Largest number of scores computed at a time on MPS, 256 MB in float32."""

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, unplaced_key_count: int = 0
    ) -> torch.Tensor:
        """
        Attend with projected tokens.

        Parameters
        ----------
        query : torch.Tensor
            Queries, every position of one image row by row, shape (1, S, C).
        key : torch.Tensor
            Keys, one or more images one after another and then the keys without position, shape (1, K, C).
        value : torch.Tensor
            Values, shape (1, K, C).
        unplaced_key_count : int, optional
            Number of keys at the end that have no position.

        Returns
        -------
        torch.Tensor
            Attended values, shape (1, S, C).
        """
        query, key, value = (self._split_heads(tokens) for tokens in (query, key, value))
        cosine, sine = self._rotation_of(query)
        query, key = apply_rotary_pos_emb_2d(
            query, key, cosine, sine, num_k_exclude_rope=unplaced_key_count, repeat_freqs_k=True
        )
        attended: list[torch.Tensor] = [
            functional.scaled_dot_product_attention(block, key, value)
            for block in torch.split(query, self._block_size(query, key), dim=2)
        ]
        return torch.cat(attended, dim=2).transpose(1, 2).flatten(2)

    def _split_heads(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens.view(*tokens.shape[:2], self.HEAD_COUNT, -1).transpose(1, 2)

    def _rotation_of(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        token_count, head_size = query.shape[2:]
        exponents: torch.Tensor = torch.arange(0, head_size, 4, device=query.device, dtype=torch.float32) / head_size
        frequencies: torch.Tensor = 1.0 / self.BASE_PERIOD**exponents
        positions: torch.Tensor = torch.arange(token_count, device=query.device)
        width: int = math.isqrt(token_count)
        columns: torch.Tensor = torch.outer((positions % width).float(), frequencies)
        rows: torch.Tensor = torch.outer((positions // width).float(), frequencies)
        angles: torch.Tensor = torch.cat([columns, rows], dim=1).repeat_interleave(2, dim=1)[None, None]
        return angles.cos(), angles.sin()

    def _block_size(self, query: torch.Tensor, key: torch.Tensor) -> int:
        if query.device.type != "mps":
            return query.shape[2]
        return max(1, self.SCORE_LIMIT // (self.HEAD_COUNT * key.shape[2]))
