from dataclasses import dataclass

from array_type import BoolArray
from geometry import Box2D

from ...results import ObjectMask


@dataclass(frozen=True, eq=False)
class TrackedObject(ObjectMask):
    """
    One tracked object on one video frame.

    Attributes
    ----------
    object_id : int
        Identifier the object was prompted with.
    frame_index : int
        Index of the frame in the video.
    mask : BoolArray
        Pixels of the object on the frame, shape (H, W); empty when the object is occluded or out of view.
    box : Box2D | None
        Bounding box of ``mask`` in absolute XYXY pixel coordinates with exclusive right and bottom edges; ``None``
        for an empty mask.
    presence_score : float
        Probability that the object is visible on the frame, in ``[0, 1]``.
    """

    object_id: int
    frame_index: int
    mask: BoolArray
    box: Box2D | None
    presence_score: float

    @property
    def is_visible(self) -> bool:
        """
        Whether the object has at least one pixel on the frame.

        Returns
        -------
        bool
            True if ``mask`` is not empty.
        """
        return bool(self.mask.any())
