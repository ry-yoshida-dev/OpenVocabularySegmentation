from enum import IntEnum

import numpy as np
from array_type import BoolArray, Int64Array


class PointLabel(IntEnum):
    """
    Labels of the prompt tokens read by the prompt encoders of SAM-family models.

    Points, box corners and placeholders share one token sequence; the label picks the learned embedding added to the
    positional encoding of each token, and a placeholder replaces it by the not-a-point embedding.

    Attributes
    ----------
    POSITIVE : int
        Point on the object.
    NEGATIVE : int
        Point off the object.
    NOT_A_POINT : int
        Placeholder standing for no point: the stand-in for a prompt with neither points nor a box, and the padding
        token the encoders append after the points of a prompt without box (and, for SAM 2, after every box).
    BOX_TOP_LEFT : int
        Top-left corner of a box.
    BOX_BOTTOM_RIGHT : int
        Bottom-right corner of a box.
    """

    POSITIVE = 1
    NEGATIVE = 0
    NOT_A_POINT = -1
    BOX_TOP_LEFT = 2
    BOX_BOTTOM_RIGHT = 3

    @classmethod
    def of_points(cls, is_positive: BoolArray) -> Int64Array:
        """
        Label points on or off the object.

        Parameters
        ----------
        is_positive : BoolArray
            Whether each point is on the object, shape (P,).

        Returns
        -------
        Int64Array
            ``POSITIVE`` or ``NEGATIVE`` of each point, shape (P,).
        """
        return np.where(is_positive, cls.POSITIVE, cls.NEGATIVE).astype(np.int64)
