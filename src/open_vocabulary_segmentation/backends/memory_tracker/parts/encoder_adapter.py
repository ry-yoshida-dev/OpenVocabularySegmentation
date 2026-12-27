import torch
from inference_engine import ModelRuntime

from .adapter import RuntimeAdapter


class MemoryEncoderAdapter(RuntimeAdapter):
    """
    Stands in for the memory encoder of a video model, running its part.

    SAM 3 video encodes the masks of all its tracks on the features of their frame, given once: the module broadcasts
    them, while the part takes features and masks with one batch axis, so the features are expanded to the masks,
    which projects the same features once per object.
    """

    def __init__(self, part: ModelRuntime) -> None:
        """
        Parameters
        ----------
        part : ModelRuntime
            Part of ``MemoryEncoderModule``.
        """
        super().__init__()
        self._part: ModelRuntime = part

    def forward(self, vision_features: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode the memory of the objects of a frame.

        Parameters
        ----------
        vision_features : torch.Tensor
            Main features of the frame, shape (B, C, h, w) or (1, C, h, w) for every object.
        masks : torch.Tensor
            Scaled mask probabilities, shape (B, 1, H, W).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Spatial memory and its position encoding.
        """
        vision_features = vision_features.expand(masks.shape[0], -1, -1, -1)
        outputs: dict[str, torch.Tensor] = self.run(
            self._part, {"vision_features": vision_features, "masks": masks}, vision_features
        )
        return outputs["memory_features"], outputs["memory_position"]
