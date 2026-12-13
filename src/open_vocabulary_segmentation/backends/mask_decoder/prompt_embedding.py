from typing import TYPE_CHECKING, ClassVar, cast

import torch

from .point_label import PointLabel

if TYPE_CHECKING:
    from transformers.models.edgetam.modeling_edgetam import EdgeTamPromptEncoder
    from transformers.models.sam.modeling_sam import SamPromptEncoder
    from transformers.models.sam2.modeling_sam2 import Sam2PromptEncoder
    from transformers.models.sam3_tracker.modeling_sam3_tracker import Sam3TrackerPromptEncoder

type PromptEncoderModule = SamPromptEncoder | Sam2PromptEncoder | EdgeTamPromptEncoder | Sam3TrackerPromptEncoder


class PromptEmbedding(torch.nn.Module):
    """
    Sparse and dense prompt embeddings of a SAM-family prompt encoder, computed from ``PromptArrays``.

    The ``transformers`` prompt encoders take points, boxes and masks as optional inputs; this module reads their
    weights for one token sequence of points, box corners and padding (``PointLabel``) and a mask with a presence flag,
    so one graph serves every prompt signature with the same embeddings as the encoder itself.
    """

    LABEL_COUNT: ClassVar[int] = 4

    def __init__(self, prompt_encoder: PromptEncoderModule) -> None:
        """
        Parameters
        ----------
        prompt_encoder : PromptEncoderModule
            Prompt encoder of SAM, SAM 2, EdgeTAM or the SAM 3 tracker.
        """
        super().__init__()
        self.prompt_encoder: PromptEncoderModule = prompt_encoder

    def forward(
        self, points: torch.Tensor, labels: torch.Tensor, mask_input: torch.Tensor, has_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Embed the tokens and the mask of a prompt pass.

        Parameters
        ----------
        points : torch.Tensor
            Token coordinates in the model input frame, shape (1, N, T, 2).
        labels : torch.Tensor
            ``PointLabel`` of every token, shape (1, N, T).
        mask_input : torch.Tensor
            Mask logits or zeros, shape (1, 1, h, w).
        has_mask : torch.Tensor
            1 when ``mask_input`` is a prompt, else 0, shape (1,).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Sparse embeddings, shape (1, N, T, C), and dense embeddings, shape (1, C, h', w').
        """
        encoder: PromptEncoderModule = self.prompt_encoder
        size: int = cast(int, encoder.input_image_size)
        sparse: torch.Tensor = encoder.shared_embedding(points + 0.5, (size, size))
        sparse = torch.where(labels[..., None] == PointLabel.NOT_A_POINT, encoder.not_a_point_embed.weight, sparse)
        is_labeled: torch.Tensor = (labels >= 0)[..., None].to(sparse.dtype)
        sparse = sparse + self._label_embeddings()[labels.clamp(min=0)] * is_labeled
        mask_embedding: torch.Tensor = encoder.mask_embed(mask_input)
        no_mask: torch.Tensor = encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand_as(mask_embedding)
        presence: torch.Tensor = has_mask.reshape(1, 1, 1, 1).to(mask_embedding.dtype)
        return sparse, presence * mask_embedding + (1 - presence) * no_mask

    def _label_embeddings(self) -> torch.Tensor:
        point_embed: torch.nn.Module = self.prompt_encoder.point_embed
        if isinstance(point_embed, torch.nn.Embedding):
            return point_embed.weight[: self.LABEL_COUNT]
        embeddings: list[torch.nn.Embedding] = [cast(torch.nn.Embedding, module) for module in point_embed.children()]
        return torch.cat([embedding.weight for embedding in embeddings[: self.LABEL_COUNT]])
