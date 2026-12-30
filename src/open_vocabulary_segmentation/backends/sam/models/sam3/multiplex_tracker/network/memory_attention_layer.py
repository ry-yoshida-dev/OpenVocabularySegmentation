import torch
from torch.nn import functional

from .rotary_attention import RotaryAttention


class MemoryAttentionLayer(torch.nn.Module):
    """
    Transformer layer in which the tokens of a frame attend to themselves, then to the memory.

    The memory is looked up by what the images show as well as by the tokens: queries and keys add a projection of the
    image features of their own frame.
    """

    def __init__(self, hidden_size: int, feed_forward_size: int) -> None:
        """
        Parameters
        ----------
        hidden_size : int
            Size of the tokens.
        feed_forward_size : int
            Size inside the feed-forward network.
        """
        super().__init__()
        self.self_query: torch.nn.Linear = torch.nn.Linear(hidden_size, hidden_size)
        self.self_key: torch.nn.Linear = torch.nn.Linear(hidden_size, hidden_size)
        self.self_value: torch.nn.Linear = torch.nn.Linear(hidden_size, hidden_size)
        self.self_output: torch.nn.Linear = torch.nn.Linear(hidden_size, hidden_size)
        self.memory_query: torch.nn.Linear = torch.nn.Linear(hidden_size, hidden_size)
        self.memory_key: torch.nn.Linear = torch.nn.Linear(hidden_size, hidden_size)
        self.memory_value: torch.nn.Linear = torch.nn.Linear(hidden_size, hidden_size)
        self.memory_output: torch.nn.Linear = torch.nn.Linear(hidden_size, hidden_size)
        self.image_query: torch.nn.Linear = torch.nn.Linear(hidden_size, hidden_size)
        self.image_key: torch.nn.Linear = torch.nn.Linear(hidden_size, hidden_size)
        self.feed_forward_in: torch.nn.Linear = torch.nn.Linear(hidden_size, feed_forward_size)
        self.feed_forward_out: torch.nn.Linear = torch.nn.Linear(feed_forward_size, hidden_size)
        self.self_norm: torch.nn.LayerNorm = torch.nn.LayerNorm(hidden_size)
        self.memory_norm: torch.nn.LayerNorm = torch.nn.LayerNorm(hidden_size)
        self.feed_forward_norm: torch.nn.LayerNorm = torch.nn.LayerNorm(hidden_size)
        self.attention: RotaryAttention = RotaryAttention()

    def forward(
        self,
        tokens: torch.Tensor,
        image: torch.Tensor,
        memory: torch.Tensor,
        memory_image: torch.Tensor,
        memory_position: torch.Tensor,
        pointer_token_count: int,
    ) -> torch.Tensor:
        """
        Update the tokens of a frame.

        Parameters
        ----------
        tokens : torch.Tensor
            Tokens of the frame, shape (1, S, C).
        image : torch.Tensor
            Image features of the frame, shape (1, S, C).
        memory : torch.Tensor
            Mask memories, then object pointers, shape (1, K, C).
        memory_image : torch.Tensor
            Image features of the frames of the mask memories, zeros for the pointers, shape (1, K, C).
        memory_position : torch.Tensor
            Position and time codes of the memory, shape (1, K, C).
        pointer_token_count : int
            Number of object pointers at the end of the memory.

        Returns
        -------
        torch.Tensor
            Updated tokens, shape (1, S, C).
        """
        normed: torch.Tensor = self.self_norm(tokens)
        attended: torch.Tensor = self.attention(self.self_query(normed), self.self_key(normed), self.self_value(normed))
        tokens = tokens + self.self_output(attended)
        attended = self.attention(
            self.image_query(image) + self.memory_query(self.memory_norm(tokens)),
            self.image_key(memory_image) + self.memory_key(memory) + memory_position,
            self.memory_value(memory),
            pointer_token_count,
        )
        tokens = tokens + self.memory_output(attended)
        hidden: torch.Tensor = functional.gelu(self.feed_forward_in(self.feed_forward_norm(tokens)))
        updated: torch.Tensor = tokens + self.feed_forward_out(hidden)
        return updated
