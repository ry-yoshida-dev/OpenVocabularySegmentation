from collections.abc import Mapping, Sequence
from typing import ClassVar

import numpy as np
import torch
from image_container import BinaryImage
from image_tools import ImageSize
from torch.nn import functional

from ......prompt import ObjectPrompt
from ....mask_decoder import PointLabel
from .bucket import Bucket
from .bucket_masks import BucketMasks
from .frame_encoding import FrameEncoding
from .given_mask import GivenMask
from .memory_limits import MemoryLimits
from .network import MultiplexTrackerModel, ObjectMasks
from .prompt_masks import PromptMasks
from .remembered_frame import RememberedFrame
from .slot_count import SLOT_COUNT


class BucketPool:
    """
    Every tracked object of a video, distributed over buckets.

    An object marked by points or a box has a bucket of its own. Objects given by their masks on one frame share
    buckets, in the order of the prompts, unless their masks overlap: a pixel belongs to one object of a bucket, so a
    mask inside another would erase it. As long as nothing but that frame is remembered, further masks on it are
    distributed anew with the earlier ones, so it does not matter in how many calls they come.

    An object corrected on another frame leaves a shared bucket for one of its own, unless every object of the bucket
    gets a new mask on that frame.
    """

    OVERLAP_LIMIT: ClassVar[float] = 0.1
    """Largest share of the smaller of two masks that may lie in the other one within a bucket."""

    def __init__(
        self,
        model: MultiplexTrackerModel,
        limits: MemoryLimits,
        multimask_maximum_point_count: int,
        storage_device: torch.device,
    ) -> None:
        """
        Parameters
        ----------
        model : MultiplexTrackerModel
            Model to track with.
        limits : MemoryLimits
            How much of the past a frame attends to.
        multimask_maximum_point_count : int
            Most prompt points for which the best of three masks is taken.
        storage_device : torch.device
            Device the memory is kept on.
        """
        self._model: MultiplexTrackerModel = model
        self._limits: MemoryLimits = limits
        self._multimask_maximum_point_count: int = multimask_maximum_point_count
        self._storage_device: torch.device = storage_device
        self._buckets: list[Bucket] = []
        self._given_masks: dict[int, GivenMask] = {}

    @property
    def buckets(self) -> tuple[Bucket, ...]:
        """
        Buckets that hold an object.

        Returns
        -------
        tuple[Bucket, ...]
            Buckets, the oldest first.
        """
        return tuple(self._buckets)

    @property
    def first_prompted_frame_index(self) -> int:
        """
        Earliest frame an object was prompted on.

        Returns
        -------
        int
            Index of the frame.
        """
        return min(min(bucket.memory.prompted_frames) for bucket in self._buckets)

    def clear(self) -> None:
        """
        Forget every object.
        """
        self._buckets.clear()
        self._given_masks.clear()

    def remove(self, object_id: int) -> None:
        """
        Stop tracking an object.

        Parameters
        ----------
        object_id : int
            Object of one of the buckets.
        """
        bucket: Bucket = self._bucket_with(object_id)
        bucket.retire(object_id)
        self._given_masks.pop(object_id, None)
        if not bucket.object_ids:
            self._buckets.remove(bucket)

    def prompt(
        self,
        frame_index: int,
        encoding: FrameEncoding,
        prompts: Mapping[int, ObjectPrompt],
        image_size: ImageSize,
    ) -> None:
        """
        Add or correct objects on a frame.

        Parameters
        ----------
        frame_index : int
            Index of the frame.
        encoding : FrameEncoding
            Image features of the frame.
        prompts : Mapping[int, ObjectPrompt]
            Points, box or mask of each object by its identifier.
        image_size : ImageSize
            Size of the frames.
        """
        given: dict[int, GivenMask] = self._take_back_given_masks(frame_index)
        for object_id in prompts:
            given.pop(object_id, None)
            self._given_masks.pop(object_id, None)
        corrected: dict[int, GivenMask] = {}
        for object_id, prompt in prompts.items():
            if not isinstance(prompt.mask, BinaryImage):
                prediction: ObjectMasks = self._segment_marked(encoding, prompt, image_size)
                self._bucket_of_its_own(object_id).add_prompt(frame_index, encoding, prediction)
                continue
            mask: GivenMask = self._read_mask(encoding, prompt.mask)
            if self._is_tracked(object_id):
                corrected[object_id] = mask
            else:
                given[object_id] = mask
        for group in self._groups_of_corrected(corrected):
            is_alone: bool = len(group) == 1
            bucket: Bucket = self._bucket_of_its_own(group[0]) if is_alone else self._bucket_with(group[0])
            self._add_given(frame_index, encoding, bucket, corrected)
        for group in self._groups_of(given):
            self._add_given(frame_index, encoding, self._new_bucket(group), given)
        self._given_masks |= given

    def look_at(self, frame_index: int, encoding: FrameEncoding, frame_count: int) -> list[BucketMasks]:
        """
        Get the masks of every object on a frame, predicting those not remembered; nothing is remembered.

        Parameters
        ----------
        frame_index : int
            Index of the frame.
        encoding : FrameEncoding
            Image features of the frame.
        frame_count : int
            Number of frames of the video.

        Returns
        -------
        list[BucketMasks]
            Masks of the objects of each bucket.
        """
        masks: list[BucketMasks] = []
        for bucket in self._buckets:
            frame: RememberedFrame | None = bucket.memory.frame_at(frame_index)
            masks.append(
                bucket.predict(frame_index, encoding, is_reverse=False, frame_count=frame_count)
                if frame is None
                else frame.masks.select(bucket.object_ids)
            )
        return masks

    def track(
        self, frame_index: int, encoding: FrameEncoding, is_reverse: bool, frame_count: int | None
    ) -> list[BucketMasks]:
        """
        Track every object on a frame; the masks of those prompted on it stay as they are.

        Parameters
        ----------
        frame_index : int
            Index of the frame.
        encoding : FrameEncoding
            Image features of the frame.
        is_reverse : bool
            Whether the frames are tracked from the last to the first.
        frame_count : int | None
            Number of frames of the video; None for a stream.

        Returns
        -------
        list[BucketMasks]
            Masks of the objects of each bucket.
        """
        masks: list[BucketMasks] = []
        for bucket in self._buckets:
            prompted: RememberedFrame | None = bucket.memory.prompted_frames.get(frame_index)
            if prompted is None:
                masks.append(bucket.track(frame_index, encoding, is_reverse, frame_count))
            else:
                masks.append(prompted.masks.select(bucket.object_ids))
        return masks

    def _take_back_given_masks(self, frame_index: int) -> dict[int, GivenMask]:
        """
        Dissolve the buckets that remember nothing but the masks given on a frame.
        """
        given: dict[int, GivenMask] = {}
        for bucket in self.buckets:
            is_given: bool = all(object_id in self._given_masks for object_id in bucket.object_ids)
            if is_given and bucket.memory.frame_indices == frozenset({frame_index}):
                given |= {object_id: self._given_masks[object_id] for object_id in bucket.object_ids}
                self._buckets.remove(bucket)
        return given

    def _groups_of_corrected(self, masks: Mapping[int, GivenMask]) -> list[list[int]]:
        """
        Objects whose bucket is kept, because all of its objects are corrected together, and the others one by one.
        """
        groups: list[list[int]] = []
        for bucket in self._buckets:
            corrected: list[int] = [object_id for object_id in bucket.object_ids if object_id in masks]
            is_whole: bool = len(corrected) == len(bucket.object_ids)
            if is_whole and len(self._groups_of({object_id: masks[object_id] for object_id in corrected})) == 1:
                groups.append(corrected)
            else:
                groups.extend([object_id] for object_id in corrected)
        return groups

    def _groups_of(self, masks: Mapping[int, GivenMask]) -> list[list[int]]:
        """
        Put each object into the first group with room whose masks it does not overlap.
        """
        groups: list[list[int]] = []
        for object_id, mask in masks.items():
            for group in groups:
                if len(group) < SLOT_COUNT and all(
                    mask.is_separate_from(masks[other_id], self.OVERLAP_LIMIT) for other_id in group
                ):
                    group.append(object_id)
                    break
            else:
                groups.append([object_id])
        return groups

    def _add_given(
        self, frame_index: int, encoding: FrameEncoding, bucket: Bucket, masks: Mapping[int, GivenMask]
    ) -> None:
        own: list[GivenMask] = [masks[object_id] for object_id in bucket.object_ids]
        pointers: torch.Tensor = torch.cat([mask.pointer for mask in own])
        covered: torch.Tensor = torch.stack([mask.mask for mask in own]).to(pointers.device)
        prediction: ObjectMasks = ObjectMasks(
            mask_logits=PromptMasks.of_given(covered, self._model.prompting.mask_logit_size),
            presence_logits=torch.cat([mask.presence_logit for mask in own]),
            pointers=pointers,
        )
        bucket.add_prompt(frame_index, encoding, prediction)

    def _read_mask(self, encoding: FrameEncoding, image: BinaryImage) -> GivenMask:
        mask: torch.Tensor = torch.from_numpy(np.array(image.value, dtype=np.bool_))
        size: int = self._model.prompting.mask_input_size
        embedding: torch.Tensor = encoding.prompting.embedding
        resized: torch.Tensor = functional.interpolate(
            mask[None, None].float().to(embedding.device),
            size=(size, size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        prediction: ObjectMasks = self._model.prompting.segment_mask(
            encoding.prompting, resized[0, 0].to(embedding.dtype)
        )
        return GivenMask(mask=mask, presence_logit=prediction.presence_logits, pointer=prediction.pointers)

    def _segment_marked(self, encoding: FrameEncoding, prompt: ObjectPrompt, image_size: ImageSize) -> ObjectMasks:
        """
        Segment an object marked by points, a box or both, without looking at the memory.
        """
        points: list[np.ndarray] = [prompt.point_xy]
        labels: list[np.ndarray] = [PointLabel.of_points(prompt.is_point_positive)]
        if prompt.xyxy is not None:
            points.insert(0, prompt.xyxy.reshape(2, 2))
            labels.insert(0, np.array([PointLabel.BOX_TOP_LEFT, PointLabel.BOX_BOTTOM_RIGHT]))
        scale: np.ndarray = self._model.prompting.input_size / np.array([image_size.width, image_size.height])
        coordinates: np.ndarray = np.concatenate(points) * scale
        embedding: torch.Tensor = encoding.prompting.embedding
        prediction: ObjectMasks = self._model.prompting.segment_points(
            encoding.prompting,
            torch.from_numpy(coordinates).to(torch.float32).to(embedding.device, embedding.dtype),
            torch.from_numpy(np.concatenate(labels)).to(embedding.device),
            is_multimask=len(coordinates) <= self._multimask_maximum_point_count,
        )
        return ObjectMasks(
            mask_logits=PromptMasks.of_segmented(
                torch.where(prediction.is_present[:, None, None], prediction.mask_logits, Bucket.ABSENT_MASK_LOGIT),
                image_size,
            ),
            presence_logits=prediction.presence_logits,
            pointers=prediction.pointers,
        )

    def _bucket_of_its_own(self, object_id: int) -> Bucket:
        if not self._is_tracked(object_id):
            return self._new_bucket([object_id])
        bucket: Bucket = self._bucket_with(object_id)
        if len(bucket.object_ids) > 1:
            bucket = bucket.extract(object_id)
            self._buckets.append(bucket)
        return bucket

    def _new_bucket(self, object_ids: Sequence[int]) -> Bucket:
        bucket: Bucket = Bucket(self._model, self._limits, self._storage_device, object_ids)
        self._buckets.append(bucket)
        return bucket

    def _bucket_with(self, object_id: int) -> Bucket:
        return next(bucket for bucket in self._buckets if object_id in bucket.object_ids)

    def _is_tracked(self, object_id: int) -> bool:
        return any(object_id in bucket.object_ids for bucket in self._buckets)
