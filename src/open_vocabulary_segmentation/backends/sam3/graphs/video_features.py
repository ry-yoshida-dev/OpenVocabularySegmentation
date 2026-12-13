from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class Sam3VideoFeatures:
    """
    Features of a frame from ``Sam3VideoVisionGraph``, handed by the video model from the vision encoder to the
    detector and to the tracker in place of the vision encoder output.

    Attributes
    ----------
    outputs : dict[str, torch.Tensor]
        Outputs of the vision graph by name.
    """

    outputs: dict[str, torch.Tensor]
