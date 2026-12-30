from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class MemoryLimits:
    """
    How much of the past a frame attends to.

    Attributes
    ----------
    mask_memory_count : int
        Number of age codes of the mask memories; the masks of one tracked frame less are attended to.
    pointer_frame_count : int
        Number of frames whose object pointers are attended to, counting the frame itself.
    attended_prompted_frame_count : int
        Largest number of prompted frames attended to; 0 for every one.
    """

    mask_memory_count: int
    pointer_frame_count: int
    attended_prompted_frame_count: int
