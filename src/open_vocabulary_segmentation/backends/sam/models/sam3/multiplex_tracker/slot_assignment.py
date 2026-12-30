from collections.abc import Sequence

import torch

from .slot_count import SLOT_COUNT


class SlotAssignment:
    """
    Which object each of the 16 slots of a bucket holds.

    Objects take their slots when the bucket is made. A slot whose object is retired stays empty, since what the bucket
    remembers of past frames still shows that object in it; to the model it is the same as a slot never used.
    """

    def __init__(self, object_ids: Sequence[int]) -> None:
        """
        Parameters
        ----------
        object_ids : Sequence[int]
            Objects by slot, from the first slot on.

        Raises
        ------
        ValueError
            If there is no object, there are more than slots, or one repeats.
        """
        if not 0 < len(object_ids) <= SLOT_COUNT:
            raise ValueError(f"a bucket holds 1 to {SLOT_COUNT} objects. got {len(object_ids)}")
        if len(set(object_ids)) != len(object_ids):
            raise ValueError(f"an object takes one slot. got {list(object_ids)}")
        self._slots: dict[int, int] = {object_id: slot for slot, object_id in enumerate(object_ids)}

    @property
    def object_ids(self) -> tuple[int, ...]:
        """
        Objects the slots hold.

        Returns
        -------
        tuple[int, ...]
            Identifiers in the order of the slots.
        """
        return tuple(self._slots)

    @property
    def is_used(self) -> torch.Tensor:
        """
        Whether each slot holds an object.

        Returns
        -------
        torch.Tensor
            True for the used slots, shape (M,), on the CPU.
        """
        is_used: torch.Tensor = torch.zeros(SLOT_COUNT, dtype=torch.bool)
        is_used[self._positions()] = True
        return is_used

    def slot_of(self, object_id: int) -> int:
        """
        Slot of an object.

        Parameters
        ----------
        object_id : int
            Object the bucket holds.

        Returns
        -------
        int
            Index of its slot.
        """
        return self._slots[object_id]

    def retire(self, object_id: int) -> None:
        """
        Empty the slot of an object for good.

        Parameters
        ----------
        object_id : int
            Object the bucket holds.
        """
        del self._slots[object_id]

    def to_slots(self, values: torch.Tensor) -> torch.Tensor:
        """
        Lay out one value per object by slot.

        Parameters
        ----------
        values : torch.Tensor
            Value of each object in the order of ``object_ids``, shape (N, ...).

        Returns
        -------
        torch.Tensor
            Value of each slot, zeros for the empty ones, shape (M, ...).
        """
        slots: torch.Tensor = values.new_zeros(SLOT_COUNT, *values.shape[1:])
        slots[self._positions()] = values
        return slots

    def from_slots(self, slots: torch.Tensor) -> torch.Tensor:
        """
        Take the values of the objects out of those of the slots.

        Parameters
        ----------
        slots : torch.Tensor
            Value of each slot, shape (M, ...).

        Returns
        -------
        torch.Tensor
            Value of each object in the order of ``object_ids``, shape (N, ...).
        """
        return slots[self._positions()]

    def _positions(self) -> list[int]:
        return list(self._slots.values())
