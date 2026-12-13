from dataclasses import dataclass

import torch


@dataclass(eq=False)
class TrackerImageFeatures:
    """
    Image features of a frame as ``get_image_features`` of a video model returns them, read by attribute.

    Attributes
    ----------
    fpn_hidden_states : list[torch.Tensor]
        Feature maps from the highest resolution to the main features, each of shape (h·w, B, C).
    fpn_position_encoding : list[torch.Tensor]
        Position encodings of the feature maps, in the same order and shape.
    hidden_states : None
        Intermediate states of the encoder, which a graph does not return.
    attentions : None
        Attention weights of the encoder, which a graph does not return.
    """

    fpn_hidden_states: list[torch.Tensor]
    fpn_position_encoding: list[torch.Tensor]
    hidden_states: None = None
    attentions: None = None
