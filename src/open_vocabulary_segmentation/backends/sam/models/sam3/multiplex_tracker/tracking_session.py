from collections.abc import Iterator, Mapping, Sequence
from typing import ClassVar

import numpy as np
import torch
from array_type import BoolArray, Float64Array
from image_tools import ImageSize
from inference_engine import TorchDevicePlacement
from PIL import Image
from sam31_tracker import BucketMasks, BucketPool, FrameEncoding, MultiplexTrackerModel
from transformers import BatchEncoding, Sam3TrackerVideoProcessor

from ......postprocessing import MaskBinarizer
from ......prompt import ObjectPrompt
from ......video.object_tracking import ObjectTrackingSession, TrackedFrame
from .prompt_converter import PromptConverter


class MultiplexTrackingSession(ObjectTrackingSession):
    """
    Tracking session of SAM 3.1, whose objects are tracked up to 16 at a time.

    The features of the latest frame are kept, so prompting it again does not encode it again.
    """

    MASK_THRESHOLD: ClassVar[float] = 0.0

    def __init__(
        self,
        model: MultiplexTrackerModel,
        processor: Sam3TrackerVideoProcessor,
        device_placement: TorchDevicePlacement,
        pool: BucketPool,
        storage_device: torch.device,
        frames: Sequence[Image.Image] | None,
        is_frame_storage_on_device: bool,
        prompted_frame_limit: int,
    ) -> None:
        """
        Parameters
        ----------
        model : MultiplexTrackerModel
            Loaded model in evaluation mode.
        processor : Sam3TrackerVideoProcessor
            Processor of the model.
        device_placement : TorchDevicePlacement
            Device and dtype of the model.
        pool : BucketPool
            Empty pool for the objects of the video.
        storage_device : torch.device
            Device the memory is kept on.
        frames : Sequence[Image.Image] | None
            RGB frames of a whole video; None for a stream.
        is_frame_storage_on_device : bool
            Whether the frames of a whole video are preprocessed at once and kept on the device of the model.
        prompted_frame_limit : int
            Largest number of prompted frames a bucket remembers in a stream.
        """
        super().__init__(
            image_size=None if frames is None else ImageSize.from_image(frames[0]),
            frame_count=0 if frames is None else len(frames),
            is_streaming=frames is None,
        )
        self._model: MultiplexTrackerModel = model
        self._processor: Sam3TrackerVideoProcessor = processor
        self._device_placement: TorchDevicePlacement = device_placement
        self._pool: BucketPool = pool
        self._storage_device: torch.device = storage_device
        self._prompted_frame_limit: int = prompted_frame_limit
        self._frames: Sequence[Image.Image] = frames or ()
        self._pixels: list[torch.Tensor] = (
            [self._pixels_of(frame) for frame in self._frames] if is_frame_storage_on_device else []
        )
        self._latest_encoding: tuple[int, FrameEncoding] | None = None

    @property
    def pool(self) -> BucketPool:
        """
        Objects of the session, and how they share the passes of the model.

        Returns
        -------
        BucketPool
            Pool of the session.
        """
        return self._pool

    def _prompt(self, frame_index: int, prompts: Mapping[int, ObjectPrompt]) -> TrackedFrame:
        with torch.inference_mode():
            encoding: FrameEncoding = self._encoding_of(frame_index)
            self._add_prompts(frame_index, encoding, prompts)
            return self._tracked_frame_of(frame_index, self._pool.look_at(frame_index, encoding, self._frame_count))

    def _propagate(
        self, is_reverse: bool, start_frame_index: int | None, max_frame_count: int | None
    ) -> Iterator[TrackedFrame]:
        start: int = self._pool.first_prompted_frame_index if start_frame_index is None else start_frame_index
        remaining: int = start if is_reverse else self._frame_count - 1 - start
        count: int = 1 + (remaining if max_frame_count is None else min(remaining, max_frame_count))
        for offset in range(count):
            frame_index: int = start - offset if is_reverse else start + offset
            # The mode is left at every yield, since the caller runs in between.
            with torch.inference_mode():
                tracked: TrackedFrame = self._tracked_frame_of(
                    frame_index,
                    self._pool.track(frame_index, self._encoding_of(frame_index), is_reverse, self._frame_count),
                )
            yield tracked

    def _track_next(self, frame: Image.Image, frame_index: int, prompts: Mapping[int, ObjectPrompt]) -> TrackedFrame:
        image_size: ImageSize = self._require_image_size()
        if not self._object_ids:
            return TrackedFrame.empty(frame_index, image_size)
        with torch.inference_mode():
            encoding: FrameEncoding = FrameEncoding(self._model, self._pixels_of(frame), self._storage_device)
            if prompts:
                self._add_prompts(frame_index, encoding, prompts)
            tracked: TrackedFrame = self._tracked_frame_of(
                frame_index, self._pool.track(frame_index, encoding, is_reverse=False, frame_count=None)
            )
        for bucket in self._pool.buckets:
            bucket.memory.prune(frame_index, self._prompted_frame_limit)
        return tracked

    def _reset(self) -> None:
        self._pool.clear()

    def _add_prompts(self, frame_index: int, encoding: FrameEncoding, prompts: Mapping[int, ObjectPrompt]) -> None:
        image_size: ImageSize = self._require_image_size()
        self._pool.prompt(
            frame_index,
            encoding,
            {object_id: PromptConverter.convert(prompt) for object_id, prompt in prompts.items()},
            frame_height=image_size.height,
            frame_width=image_size.width,
        )

    def _pixels_of(self, frame: Image.Image) -> torch.Tensor:
        inputs: BatchEncoding = self._processor(images=frame, return_tensors="pt")
        return self._device_placement.to_model_input(inputs["pixel_values"])

    def _encoding_of(self, frame_index: int) -> FrameEncoding:
        """
        Encode a frame of a whole video, unless it is the latest one encoded.
        """
        if self._latest_encoding is not None and self._latest_encoding[0] == frame_index:
            return self._latest_encoding[1]
        # The features of one frame take hundreds of megabytes: free those of the last one first.
        self._latest_encoding = None
        pixels: torch.Tensor = self._pixels[frame_index] if self._pixels else self._pixels_of(self._frames[frame_index])
        encoding: FrameEncoding = FrameEncoding(self._model, pixels, self._storage_device)
        self._latest_encoding = (frame_index, encoding)
        return encoding

    def _tracked_frame_of(self, frame_index: int, masks: Sequence[BucketMasks]) -> TrackedFrame:
        """
        Join the masks of every bucket in the order the objects were first prompted in.
        """
        image_size: ImageSize = self._require_image_size()
        found_ids: list[int] = [object_id for bucket_masks in masks for object_id in bucket_masks.object_ids]
        order: list[int] = [found_ids.index(object_id) for object_id in self._object_ids]
        mask_logits: torch.Tensor = torch.cat([bucket_masks.mask_logits for bucket_masks in masks])[order]
        presence_logits: torch.Tensor = torch.cat([bucket_masks.presence_logits for bucket_masks in masks])[order]
        binary_masks: BoolArray = MaskBinarizer.upscaled(mask_logits, image_size, self.MASK_THRESHOLD)
        presence_scores: Float64Array = presence_logits.float().sigmoid().cpu().numpy().astype(np.float64)
        return TrackedFrame(
            frame_index=frame_index,
            object_ids=np.array(self._object_ids, dtype=np.int64),
            masks=binary_masks,
            presence_scores=presence_scores,
            image_size=image_size,
        )
