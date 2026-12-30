import torch

from .memory_limits import MemoryLimits
from .network import MemoryWindow, MultiplexTrackerModel
from .remembered_frame import RememberedFrame


class MemoryBank:
    """
    Frames a bucket remembers: those its objects were prompted on, and those they were tracked on.
    """

    def __init__(self, limits: MemoryLimits) -> None:
        """
        Parameters
        ----------
        limits : MemoryLimits
            How much of the past a frame attends to.
        """
        self._limits: MemoryLimits = limits
        self._prompted: dict[int, RememberedFrame] = {}
        self._tracked: dict[int, RememberedFrame] = {}

    @property
    def prompted_frames(self) -> dict[int, RememberedFrame]:
        """
        Frames the objects were prompted on.

        Returns
        -------
        dict[int, RememberedFrame]
            Copy of the frames by their index.
        """
        return dict(self._prompted)

    @property
    def tracked_frames(self) -> dict[int, RememberedFrame]:
        """
        Frames the objects were tracked on.

        Returns
        -------
        dict[int, RememberedFrame]
            Copy of the frames by their index.
        """
        return dict(self._tracked)

    @property
    def frame_indices(self) -> frozenset[int]:
        """
        Every remembered frame.

        Returns
        -------
        frozenset[int]
            Indices of the frames.
        """
        return frozenset(self._prompted) | frozenset(self._tracked)

    def frame_at(self, frame_index: int) -> RememberedFrame | None:
        """
        Look up a frame.

        Parameters
        ----------
        frame_index : int
            Index of the frame.

        Returns
        -------
        RememberedFrame | None
            What is remembered of it; None if nothing is.
        """
        return self._prompted.get(frame_index, self._tracked.get(frame_index))

    def add_prompted(self, frame_index: int, frame: RememberedFrame) -> None:
        """
        Remember a frame the objects were prompted on, instead of what was remembered of it.

        Parameters
        ----------
        frame_index : int
            Index of the frame.
        frame : RememberedFrame
            What to remember.
        """
        self._tracked.pop(frame_index, None)
        self._prompted[frame_index] = frame

    def add_tracked(self, frame_index: int, frame: RememberedFrame) -> None:
        """
        Remember a frame the objects were tracked on, instead of an earlier pass over it.

        Parameters
        ----------
        frame_index : int
            Index of a frame the objects were not prompted on.
        frame : RememberedFrame
            What to remember.
        """
        self._tracked[frame_index] = frame

    def window_of(
        self, frame_index: int, is_reverse: bool, frame_count: int | None, model: MultiplexTrackerModel
    ) -> MemoryWindow:
        """
        Gather what a frame attends to.

        The prompted frames closest in time are attended to, and the last tracked frames in the direction of tracking.

        Parameters
        ----------
        frame_index : int
            Index of the frame.
        is_reverse : bool
            Whether the frames are tracked from the last to the first.
        frame_count : int | None
            Number of frames of the video; None for a stream, whose length is unknown.
        model : MultiplexTrackerModel
            Model that reads the memory.

        Returns
        -------
        MemoryWindow
            Memory of the frame.
        """
        step: int = 1 if is_reverse else -1
        code_count: int = self._limits.mask_memory_count
        attended: list[int] = self._attended_prompted_frames(frame_index)
        mask_frames: list[tuple[int, RememberedFrame]] = []
        for prompted_index in attended:
            age: int = (prompted_index - frame_index) * step
            # The last code stands for every age out of range, also for frames still to come.
            code: int = code_count - 1 - (age if 0 < age < code_count else 0)
            mask_frames.append((code, self._prompted[prompted_index]))
        pointer_frames: list[tuple[int, RememberedFrame]] = [
            (abs(prompted_index - frame_index), self._prompted[prompted_index]) for prompted_index in attended
        ]
        pointer_frame_count: int = self._limits.pointer_frame_count
        if frame_count is not None:
            pointer_frame_count = min(pointer_frame_count, frame_count)
        for distance in range(1, max(code_count, pointer_frame_count)):
            past_index: int = frame_index + step * distance
            past: RememberedFrame | None = None if past_index in attended else self.frame_at(past_index)
            if past is None:
                continue
            if distance < code_count:
                mask_frames.append((distance - 1, past))
            if distance < pointer_frame_count:
                pointer_frames.append((distance, past))
        encoded: list[tuple[int, torch.Tensor, torch.Tensor]] = [
            (code, frame.mask_memory, frame.image_embedding)
            for code, frame in mask_frames
            if frame.mask_memory is not None
        ]
        return MemoryWindow(
            mask_memories=[model.to_model(memory) for _, memory, _ in encoded],
            image_features=[model.to_model(embedding) for _, _, embedding in encoded],
            age_codes=[code for code, _, _ in encoded],
            pointers=[model.to_model(frame.pointers) for _, frame in pointer_frames],
            pointer_distances=[distance for distance, _ in pointer_frames],
            pointer_distance_limit=pointer_frame_count - 1,
        )

    def prune(self, frame_index: int, prompted_frame_limit: int) -> None:
        """
        Forget what no frame after a frame of a stream attends to.

        Parameters
        ----------
        frame_index : int
            Index of the latest frame.
        prompted_frame_limit : int
            Largest number of prompted frames to keep, at least 2: the first one and the latest ones.
        """
        reach: int = max(self._limits.mask_memory_count, self._limits.pointer_frame_count) - 1
        for past_index in [index for index in self._tracked if index <= frame_index - reach]:
            del self._tracked[past_index]
        for prompted_index in sorted(self._prompted)[1 : 1 - prompted_frame_limit]:
            del self._prompted[prompted_index]

    def _attended_prompted_frames(self, frame_index: int) -> list[int]:
        """
        Closest prompted frame before a frame and closest one from it on, then the closest others.
        """
        limit: int = self._limits.attended_prompted_frame_count
        if limit == 0 or len(self._prompted) <= limit:
            return list(self._prompted)
        before: list[int] = [index for index in self._prompted if index < frame_index]
        after: list[int] = [index for index in self._prompted if index >= frame_index]
        attended: list[int] = [*sorted(before)[-1:], *sorted(after)[:1]]
        others: list[int] = sorted(
            (index for index in self._prompted if index not in attended), key=lambda index: abs(index - frame_index)
        )
        return attended + others[: limit - len(attended)]
