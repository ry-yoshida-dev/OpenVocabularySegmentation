from dataclasses import dataclass

from open_vocabulary_detector import DetectionThresholds


@dataclass(frozen=True)
class SegmentationThresholds(DetectionThresholds):
    """
    Post-processing thresholds of a segmenter: those of a detector, with the IoU measured between masks.

    Attributes
    ----------
    confidence_threshold : float
        Minimum confidence for an instance to be kept.
    nms_iou_threshold : float | None
        Mask IoU threshold of class-wise non-maximum suppression; ``None`` disables it.

    Raises
    ------
    ValueError
        If a threshold is outside ``[0, 1]``.
    """
