from typing import ClassVar

import torch
from transformers import Sam3TrackerVideoConfig

from .memory_attention_layer import MemoryAttentionLayer
from .memory_window import MemoryWindow


class MemoryAttention(torch.nn.Module):
    """
    Transformer conditioning the image features of a frame on what a bucket remembers of other frames.

    The memory is the mask memory of each remembered frame, looked up by the image features of that frame, and the
    object pointers of every slot.
    """

    POSITION_SCALE: ClassVar[float] = 0.1
    LONGEST_PERIOD: ClassVar[float] = 10000.0

    def __init__(self, config: Sam3TrackerVideoConfig) -> None:
        """
        Parameters
        ----------
        config : Sam3TrackerVideoConfig
            Sizes of the tracker.
        """
        super().__init__()
        hidden_size: int = config.memory_attention_hidden_size
        self.layers: torch.nn.ModuleList = torch.nn.ModuleList(
            MemoryAttentionLayer(hidden_size, config.memory_attention_feed_forward_hidden_size)
            for _ in range(config.memory_attention_num_layers)
        )
        self.norm: torch.nn.LayerNorm = torch.nn.LayerNorm(hidden_size)
        self.age_codes: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(config.num_maskmem, 1, 1, hidden_size))
        self.pointer_age_projection: torch.nn.Linear = torch.nn.Linear(hidden_size, hidden_size)

    def forward(self, embedding: torch.Tensor, position: torch.Tensor, window: MemoryWindow) -> torch.Tensor:
        """
        Condition a frame on the memory.

        Parameters
        ----------
        embedding : torch.Tensor
            Image features of the frame, shape (1, C, H, W).
        position : torch.Tensor
            Position code of the image features, shape (1, C, H, W).
        window : MemoryWindow
            Memory of at least one frame.

        Returns
        -------
        torch.Tensor
            Conditioned features, shape (1, C, H, W).
        """
        image: torch.Tensor = self._tokens_of(embedding)
        image_position: torch.Tensor = self._tokens_of(position)
        pointers: torch.Tensor = torch.cat(list(window.pointers))[None]
        memory: torch.Tensor = torch.cat(
            [*(self._tokens_of(memory) for memory in window.mask_memories), pointers], dim=1
        )
        memory_image: torch.Tensor = torch.cat(
            [*(self._tokens_of(features) for features in window.image_features), torch.zeros_like(pointers)], dim=1
        )
        memory_position: torch.Tensor = torch.cat(
            [
                *(image_position + self.age_codes[code] for code in window.age_codes),
                self._pointer_position(window, image.dtype)[None],
            ],
            dim=1,
        )
        tokens: torch.Tensor = image + self.POSITION_SCALE * image_position
        for layer in self.layers:
            tokens = layer(tokens, image, memory, memory_image, memory_position, pointers.shape[1])
        normed: torch.Tensor = self.norm(tokens)
        return normed.transpose(1, 2).reshape(embedding.shape)

    @staticmethod
    def _tokens_of(features: torch.Tensor) -> torch.Tensor:
        return features.flatten(2).transpose(1, 2)

    def _pointer_position(self, window: MemoryWindow, dtype: torch.dtype) -> torch.Tensor:
        """
        Time codes of the object pointers: sines and cosines of the distances, projected.
        """
        distances: torch.Tensor = torch.tensor(
            window.pointer_distances, dtype=torch.float32, device=self.age_codes.device
        )
        wave_count: int = self.pointer_age_projection.in_features // 2
        exponents: torch.Tensor = 2 * (torch.arange(wave_count, device=distances.device) // 2) / wave_count
        angles: torch.Tensor = torch.outer(
            distances / window.pointer_distance_limit, 1.0 / self.LONGEST_PERIOD**exponents
        )
        codes: torch.Tensor = torch.cat([angles.sin(), angles.cos()], dim=1)
        projected: torch.Tensor = self.pointer_age_projection(codes.to(dtype))
        return projected.repeat_interleave(len(window.pointers[0]), dim=0)
