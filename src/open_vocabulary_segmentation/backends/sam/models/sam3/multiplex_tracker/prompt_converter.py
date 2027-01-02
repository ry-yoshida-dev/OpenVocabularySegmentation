import numpy as np
import torch
from image_container import BinaryImage
from sam31_tracker import MaskPrompt, PointPrompt

from ......prompt import ObjectPrompt
from ....mask_decoder import PointLabel


class PromptConverter:
    """
    Turns the prompts of this package into those of ``sam31_tracker``.
    """

    @classmethod
    def convert(cls, prompt: ObjectPrompt) -> PointPrompt | MaskPrompt:
        """
        Convert the prompt of one object.

        Parameters
        ----------
        prompt : ObjectPrompt
            Points, box or mask of the object.

        Returns
        -------
        PointPrompt | MaskPrompt
            The same prompt as tensors.
        """
        if isinstance(prompt.mask, BinaryImage):
            return MaskPrompt(torch.from_numpy(np.array(prompt.mask.value, dtype=np.bool_)))
        points: list[np.ndarray] = [prompt.point_xy]
        labels: list[np.ndarray] = [PointLabel.of_points(prompt.is_point_positive)]
        if prompt.xyxy is not None:
            points.insert(0, prompt.xyxy.reshape(2, 2))
            labels.insert(0, np.array([PointLabel.BOX_TOP_LEFT, PointLabel.BOX_BOTTOM_RIGHT]))
        return PointPrompt(
            points=torch.from_numpy(np.concatenate(points)), labels=torch.from_numpy(np.concatenate(labels))
        )
