import numpy as np
import torch
from array_type import Float64Array, Int64Array
from torchvision.ops import nms


class BoxSuppressor:
    """
    Greedy non-maximum suppression of masks by the IoU of their bounding boxes.
    """

    @staticmethod
    def suppress(pixel_xyxy: Int64Array, scores: Float64Array, iou_threshold: float) -> Int64Array:
        """
        Select the boxes that do not overlap a box of a higher score.

        Parameters
        ----------
        pixel_xyxy : Int64Array
            Boxes as pixel bounds, shape (N, 4).
        scores : Float64Array
            Preference of each box, shape (N,).
        iou_threshold : float
            Box IoU above which the box of the lower score is removed.

        Returns
        -------
        Int64Array
            Indices of the kept boxes, by descending score.
        """
        kept: torch.Tensor = nms(
            torch.from_numpy(pixel_xyxy.astype(np.float32)).reshape(-1, 4),
            torch.from_numpy(scores.astype(np.float32)),
            iou_threshold,
        )
        return kept.numpy().astype(np.int64)
