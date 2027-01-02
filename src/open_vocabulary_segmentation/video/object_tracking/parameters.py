from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class ObjectTrackingParameters:
    """
    Overrides of the mask head and memory selection of a video object tracker; ``None`` keeps the value of the
    checkpoint.

    Defaults in brackets are those of SAM 2.1 and EdgeTAM, then of the SAM 3 tracker where they differ;
    those of SAM 3.1 are those of the SAM 3 tracker. SAM 3.1 has no single-mask head for tracked frames, so it refuses
    values that ask for one.

    The three-mask head resolves ambiguous prompts by keeping the candidate with the highest predicted IoU. It is used
    on a frame when it is enabled, the object is prompted on a frame it was not tracked on yet or
    ``is_multimask_used_on_tracking`` holds, and the frame's prompt point count lies in
    ``[multimask_minimum_point_count, multimask_maximum_point_count]``; frames without a prompt count no point.

    Attributes
    ----------
    is_multimask_enabled : bool | None
        Whether the three-mask head may be used at all (``multimask_output_in_sam``, true).
    is_multimask_used_on_tracking : bool | None
        Whether it may also be used on frames the object was already tracked on: propagated frames and corrections
        (``multimask_output_for_tracking``, true).
    multimask_minimum_point_count : int | None
        Fewest prompt points for the three-mask head (``multimask_min_pt_num``, 0).
    multimask_maximum_point_count : int | None
        Most prompt points for the three-mask head (``multimask_max_pt_num``, 1).
    attended_conditioning_frame_count : int | None
        Prompted frames each frame attends to in its memory: the closest before and after it, then the temporally
        closest others; ``0`` attends to every prompted frame (``max_cond_frame_num``, every one; 4).

    Raises
    ------
    ValueError
        If a count is negative, the minimum point count exceeds the maximum, or the attended conditioning frame
        count is 1, since the closest frames before and after are always attended to.
    """

    is_multimask_enabled: bool | None = None
    is_multimask_used_on_tracking: bool | None = None
    multimask_minimum_point_count: int | None = None
    multimask_maximum_point_count: int | None = None
    attended_conditioning_frame_count: int | None = None

    def __post_init__(self) -> None:
        for name, count in (
            ("multimask_minimum_point_count", self.multimask_minimum_point_count),
            ("multimask_maximum_point_count", self.multimask_maximum_point_count),
            ("attended_conditioning_frame_count", self.attended_conditioning_frame_count),
        ):
            if count is not None and count < 0:
                raise ValueError(f"{name} must not be negative. got {count}")
        if self.attended_conditioning_frame_count == 1:
            raise ValueError("attended_conditioning_frame_count must be 0 (every frame) or at least 2. got 1")
        if (
            self.multimask_minimum_point_count is not None
            and self.multimask_maximum_point_count is not None
            and self.multimask_minimum_point_count > self.multimask_maximum_point_count
        ):
            raise ValueError(
                f"multimask_minimum_point_count ({self.multimask_minimum_point_count}) must not exceed "
                + f"multimask_maximum_point_count ({self.multimask_maximum_point_count})."
            )
