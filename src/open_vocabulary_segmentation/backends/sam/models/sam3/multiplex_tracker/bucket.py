from collections.abc import Sequence
from typing import ClassVar, Self

import torch

from .bucket_masks import BucketMasks
from .frame_encoding import FrameEncoding
from .memory_bank import MemoryBank
from .memory_limits import MemoryLimits
from .network import MultiplexTrackerModel, ObjectMasks
from .prompt_masks import PromptMasks
from .remembered_frame import RememberedFrame
from .slot_assignment import SlotAssignment


class Bucket:
    """
    Up to 16 objects that share one memory and are tracked in one pass.

    On a frame its objects are prompted on, all of them are.
    """

    ABSENT_MASK_LOGIT: ClassVar[float] = -1024.0
    MEMORY_DTYPE: ClassVar[torch.dtype] = torch.bfloat16
    """Type the mask memories are kept in, whatever the precision of the model."""

    def __init__(
        self,
        model: MultiplexTrackerModel,
        limits: MemoryLimits,
        storage_device: torch.device,
        object_ids: Sequence[int],
    ) -> None:
        """
        Parameters
        ----------
        model : MultiplexTrackerModel
            Model to track with.
        limits : MemoryLimits
            How much of the past a frame attends to.
        storage_device : torch.device
            Device the memory is kept on.
        object_ids : Sequence[int]
            Objects of the bucket, 1 to 16.
        """
        self._model: MultiplexTrackerModel = model
        self._limits: MemoryLimits = limits
        self._storage_device: torch.device = storage_device
        self._slots: SlotAssignment = SlotAssignment(object_ids)
        self._memory: MemoryBank = MemoryBank(limits)

    @property
    def object_ids(self) -> tuple[int, ...]:
        """
        Objects the bucket holds.

        Returns
        -------
        tuple[int, ...]
            Identifiers in the order of their slots.
        """
        return self._slots.object_ids

    @property
    def memory(self) -> MemoryBank:
        """
        Frames the bucket remembers.

        Returns
        -------
        MemoryBank
            Memory of the bucket.
        """
        return self._memory

    def add_prompt(self, frame_index: int, encoding: FrameEncoding, prediction: ObjectMasks) -> None:
        """
        Remember a frame every object of the bucket was prompted on.

        Parameters
        ----------
        frame_index : int
            Index of the frame.
        encoding : FrameEncoding
            Image features of the frame.
        prediction : ObjectMasks
            Masks from ``PromptMasks``, presence and pointer of each object, in the order of ``object_ids``.
        """
        masks: BucketMasks = BucketMasks(self.object_ids, prediction.mask_logits, prediction.presence_logits)
        self._memory.add_prompted(
            frame_index,
            RememberedFrame(
                masks=self._to_storage(masks),
                pointers=self._slots.to_slots(prediction.pointers).to(self._storage_device),
                image_embedding=encoding.remembered_embedding,
                mask_memory=self._encode_prompted(encoding.propagation.embedding, masks),
            ),
        )

    def predict(
        self, frame_index: int, encoding: FrameEncoding, is_reverse: bool, frame_count: int | None
    ) -> BucketMasks:
        """
        Predict the masks of the objects on a frame from the memory, without remembering the frame.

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
        BucketMasks
            Masks of the objects.
        """
        return self._masks_of(self._predict_slots(frame_index, encoding, is_reverse, frame_count))

    def track(
        self, frame_index: int, encoding: FrameEncoding, is_reverse: bool, frame_count: int | None
    ) -> BucketMasks:
        """
        Track the objects on a frame and remember it.

        Parameters
        ----------
        frame_index : int
            Index of a frame the objects were not prompted on.
        encoding : FrameEncoding
            Image features of the frame.
        is_reverse : bool
            Whether the frames are tracked from the last to the first.
        frame_count : int | None
            Number of frames of the video; None for a stream.

        Returns
        -------
        BucketMasks
            Masks of the objects.
        """
        slots: ObjectMasks = self._predict_slots(frame_index, encoding, is_reverse, frame_count)
        is_used: torch.Tensor = self._slots.is_used.to(slots.mask_logits.device)
        memory: torch.Tensor = self._model.propagation.encode_memory(
            encoding.propagation.embedding,
            slots.mask_logits,
            is_used=is_used,
            is_prompted=torch.zeros_like(is_used),
            is_present=is_used & slots.is_present,
        )
        masks: BucketMasks = self._to_storage(self._masks_of(slots))
        self._memory.add_tracked(
            frame_index,
            RememberedFrame(
                masks=masks,
                pointers=(slots.pointers * is_used[:, None]).to(self._storage_device),
                image_embedding=encoding.remembered_embedding,
                mask_memory=memory.to(self.MEMORY_DTYPE).to(self._storage_device),
            ),
        )
        return masks

    def retire(self, object_id: int) -> None:
        """
        Stop tracking an object, whose slot stays empty.

        Parameters
        ----------
        object_id : int
            Object the bucket holds.
        """
        self._slots.retire(object_id)

    def extract(self, object_id: int) -> Self:
        """
        Move an object to a bucket of its own.

        A mask memory shows all objects of a bucket. Those of the frames the object was prompted on are encoded again
        for it alone; of the frames it was tracked on, only its pointers are kept.

        Parameters
        ----------
        object_id : int
            Object the bucket holds with others.

        Returns
        -------
        Self
            New bucket with the object.
        """
        slot: int = self._slots.slot_of(object_id)
        bucket: Self = type(self)(self._model, self._limits, self._storage_device, [object_id])
        for frame_index, frame in self._memory.prompted_frames.items():
            bucket.memory.add_prompted(frame_index, bucket.adopt(frame, slot, is_prompted=True))
        for frame_index, frame in self._memory.tracked_frames.items():
            bucket.memory.add_tracked(frame_index, bucket.adopt(frame, slot, is_prompted=False))
        self.retire(object_id)
        return bucket

    def adopt(self, frame: RememberedFrame, slot: int, is_prompted: bool) -> RememberedFrame:
        """
        Take the only object of this bucket out of what another bucket remembers of a frame.

        Parameters
        ----------
        frame : RememberedFrame
            Frame of the other bucket.
        slot : int
            Slot the object had there.
        is_prompted : bool
            Whether the object was prompted on the frame, so that its mask is encoded again.

        Returns
        -------
        RememberedFrame
            The frame as this bucket remembers it.
        """
        masks: BucketMasks = frame.masks.select(self.object_ids)
        return RememberedFrame(
            masks=masks,
            pointers=self._slots.to_slots(frame.pointers[slot : slot + 1]),
            image_embedding=frame.image_embedding,
            mask_memory=self._encode_prompted(self._model.to_model(frame.image_embedding), masks)
            if is_prompted
            else None,
        )

    def _predict_slots(
        self, frame_index: int, encoding: FrameEncoding, is_reverse: bool, frame_count: int | None
    ) -> ObjectMasks:
        slots: ObjectMasks = self._model.propagation.track(
            encoding.propagation,
            self._memory.window_of(frame_index, is_reverse, frame_count, self._model),
            self._slots.is_used.to(encoding.propagation.embedding.device),
        )
        mask_logits: torch.Tensor = torch.where(
            slots.is_present[:, None, None], slots.mask_logits.float(), self.ABSENT_MASK_LOGIT
        )
        return ObjectMasks(mask_logits, slots.presence_logits, slots.pointers)

    def _masks_of(self, slots: ObjectMasks) -> BucketMasks:
        return BucketMasks(
            object_ids=self.object_ids,
            mask_logits=self._slots.from_slots(slots.mask_logits),
            presence_logits=self._slots.from_slots(slots.presence_logits),
        )

    def _to_storage(self, masks: BucketMasks) -> BucketMasks:
        return BucketMasks(
            object_ids=masks.object_ids,
            mask_logits=masks.mask_logits.to(self._storage_device),
            presence_logits=masks.presence_logits.to(self._storage_device),
        )

    def _encode_prompted(self, embedding: torch.Tensor, masks: BucketMasks) -> torch.Tensor:
        separated: torch.Tensor = PromptMasks.separate(
            masks.mask_logits.to(embedding.device), self._model.prompting.input_size
        )
        is_used: torch.Tensor = self._slots.is_used.to(embedding.device)
        memory: torch.Tensor = self._model.propagation.encode_memory(
            embedding,
            self._slots.to_slots(separated),
            is_used=is_used,
            is_prompted=is_used,
            is_present=self._slots.to_slots(masks.presence_logits.to(embedding.device) > 0),
        )
        return memory.to(self.MEMORY_DTYPE).to(self._storage_device)
