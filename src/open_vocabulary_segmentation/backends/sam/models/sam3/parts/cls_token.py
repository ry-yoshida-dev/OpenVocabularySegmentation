import torch

from ..model_outputs import Sam3ConceptModel, Sam3GeometryEncoderModel


class ClsTokenEncoder(torch.nn.Module):
    """
    CLS token the SAM 3 geometry encoder gives an image without boxes.

    Meta's code runs the geometry encoder for every prompt, so the detector always reads this token, which attends to
    the image; ``Sam3Model.forward`` leaves it out of prompts without boxes. It depends on the image alone, so it is
    encoded once per image for all queries. The steps are those of the geometry encoder without its boxes, whose pooling
    would fix the batch size of an exported part.
    """

    def __init__(self, model: Sam3ConceptModel) -> None:
        """
        Parameters
        ----------
        model : Sam3ConceptModel
            Loaded SAM 3 detector.
        """
        super().__init__()
        self.geometry_encoder: Sam3GeometryEncoderModel = model.geometry_encoder

    def forward(self, features: torch.Tensor, position_encoding: torch.Tensor) -> torch.Tensor:
        """
        Encode the token of each image.

        Parameters
        ----------
        features : torch.Tensor
            Last FPN level the detector reads, shape (B, D, h, w).
        position_encoding : torch.Tensor
            Position encoding of that level, shape (B, D, h, w).

        Returns
        -------
        torch.Tensor
            One token per image, shape (B, 1, D).
        """
        encoder: Sam3GeometryEncoderModel = self.geometry_encoder
        tokens: torch.Tensor = encoder.cls_embed.weight[None].expand(features.shape[0], -1, -1)
        tokens = encoder.prompt_layer_norm(encoder.final_proj(tokens))
        image_tokens: torch.Tensor = features.flatten(2).transpose(1, 2)
        image_positions: torch.Tensor = position_encoding.flatten(2).transpose(1, 2)
        for layer in encoder.layers:
            tokens = layer(
                prompt_feats=tokens, vision_feats=image_tokens, vision_pos_encoding=image_positions, prompt_mask=None
            )
        tokens = encoder.output_layer_norm(tokens)
        return tokens
