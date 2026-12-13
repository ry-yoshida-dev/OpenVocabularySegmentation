from collections.abc import Callable
from types import ModuleType, TracebackType
from typing import ClassVar, Self

import torch
from transformers.models.edgetam_video import modeling_edgetam_video
from transformers.models.sam2_video import modeling_sam2_video
from transformers.models.sam3_tracker_video import modeling_sam3_tracker_video


class ExportableRotaryEncoding:
    """
    Context in which the memory attention of the ``transformers`` video models applies its rotary encoding to keys in a
    form ``torch.export`` traces with dynamic memory frame and pointer counts.

    The ``transformers`` functions slice the object pointers off the keys at a size computed from the pointer count,
    which the exporter cannot bound, and branch on the memory size. Inside the context they are replaced by functions
    computing the same values: the keys are split at the pointer count, and the encoding is repeated over the memory
    frames even when there is one, which repeats it once. The replaced functions are restored on exit. Exports are
    checked against PyTorch, which runs the ``transformers`` functions.
    """

    SAM2_FUNCTION_NAME: ClassVar[str] = "apply_rotary_pos_emb_2d"
    EDGETAM_FUNCTION_NAME: ClassVar[str] = "apply_rotary_pos_emb_2d_cross_attn"

    def __init__(self) -> None:
        self._replacements: list[tuple[ModuleType, str, Callable[..., tuple[torch.Tensor, torch.Tensor]]]] = [
            (modeling_sam2_video, self.SAM2_FUNCTION_NAME, self.encode_sam2),
            (modeling_sam3_tracker_video, self.SAM2_FUNCTION_NAME, self.encode_sam2),
            (modeling_edgetam_video, self.EDGETAM_FUNCTION_NAME, self.encode_edgetam),
        ]
        self._originals: list[object] = []

    def __enter__(self) -> Self:
        self._originals = [getattr(module, name) for module, name, _ in self._replacements]
        for module, name, function in self._replacements:
            setattr(module, name, function)
        return self

    def __exit__(
        self, error_type: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        for (module, name, _), original in zip(self._replacements, self._originals, strict=True):
            setattr(module, name, original)
        self._originals = []

    @staticmethod
    def rotate(values: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """
        Rotate feature pairs in float32, as the ``transformers`` functions do.

        Parameters
        ----------
        values : torch.Tensor
            Queries or keys, shape (..., L, D).
        cos, sin : torch.Tensor
            Rotary encoding broadcasting to ``values``.

        Returns
        -------
        torch.Tensor
            Rotated values in float32.
        """
        widened: torch.Tensor = values.float()
        rotated: torch.Tensor = modeling_sam2_video.rotate_pairwise(widened)
        return widened * cos + rotated * sin

    @classmethod
    def encode_sam2(
        cls,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        num_k_exclude_rope: int = 0,
        repeat_freqs_k: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        ``apply_rotary_pos_emb_2d`` of SAM 2 and the SAM 3 tracker.

        Parameters
        ----------
        q, k : torch.Tensor
            Queries and keys, shape (B, H, L, D); the last ``num_k_exclude_rope`` keys are object pointers.
        cos, sin : torch.Tensor
            Rotary encoding of the query positions.
        num_k_exclude_rope : int, optional
            Pointer count, left unencoded.
        repeat_freqs_k : bool, optional
            Whether the keys are memory frames, each encoded like the queries.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Encoded queries and keys.
        """
        rotary_keys, pointers = torch.split(k, [k.shape[-2] - num_k_exclude_rope, num_k_exclude_rope], dim=-2)
        key_cos, key_sin = cos, sin
        if repeat_freqs_k:
            frame_count: int = rotary_keys.shape[-2] // q.shape[-2]
            key_cos, key_sin = cos.repeat(1, 1, frame_count, 1), sin.repeat(1, 1, frame_count, 1)
        encoded_keys: torch.Tensor = cls.rotate(rotary_keys, key_cos, key_sin).type_as(k)
        return cls.rotate(q, cos, sin).type_as(q), torch.cat([encoded_keys, pointers], dim=-2)

    @classmethod
    def encode_edgetam(
        cls,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        num_k_exclude_rope: int = 0,
        repeat_freqs_k: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        ``apply_rotary_pos_emb_2d_cross_attn`` of EdgeTAM.

        Parameters
        ----------
        q, k : torch.Tensor
            Queries and keys, shape (B, H, L, D); the keys are ``repeat_freqs_k`` memory frames of global tokens then
            spatial tokens, followed by ``num_k_exclude_rope`` object pointers.
        cos, sin : torch.Tensor
            Rotary encoding of the query positions.
        cos_k, sin_k : torch.Tensor
            Rotary encoding of the spatial tokens of one memory frame.
        num_k_exclude_rope : int, optional
            Pointer count, left unencoded.
        repeat_freqs_k : int, optional
            Memory frame count.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Encoded queries and keys; only spatial tokens are encoded.
        """
        rotary_keys, pointers = torch.split(k, [k.shape[-2] - num_k_exclude_rope, num_k_exclude_rope], dim=-2)
        batch_size, head_count, key_count, channels = rotary_keys.shape
        frame_tokens: int = key_count // repeat_freqs_k
        spatial_count: int = cos_k.shape[-2]
        frames: torch.Tensor = rotary_keys.view(batch_size, head_count, repeat_freqs_k, frame_tokens, channels)
        global_tokens, spatial_tokens = torch.split(frames, [frame_tokens - spatial_count, spatial_count], dim=3)
        encoded: torch.Tensor = cls.rotate(
            spatial_tokens.reshape(batch_size, head_count, -1, channels),
            cos_k.repeat(1, 1, repeat_freqs_k, 1),
            sin_k.repeat(1, 1, repeat_freqs_k, 1),
        ).view(batch_size, head_count, repeat_freqs_k, spatial_count, channels)
        keys: torch.Tensor = torch.cat([global_tokens, encoded.type_as(k)], dim=3).view(
            batch_size, head_count, key_count, channels
        )
        return cls.rotate(q, cos, sin).type_as(q), torch.cat([keys, pointers], dim=-2)
