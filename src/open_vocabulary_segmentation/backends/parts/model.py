from collections.abc import Mapping
from dataclasses import dataclass, fields

from inference_engine import ModelRuntime

from .module import SegmenterModule


@dataclass(frozen=True, eq=False)
class ModelParts[PartT: SegmenterModule | ModelRuntime]:
    """
    Every part of one model, one field per part, as the modules exported and run by PyTorch (``SegmenterModule``)
    or as the parts a model runs with any runtime (``ModelRuntime``).

    Subclasses declare the fields, named like those of the manifest of their export. A field is ``None`` when the model
    has no such part.
    """

    def by_role(self) -> Mapping[str, PartT]:
        """
        Parts the model has, by field name.

        Returns
        -------
        Mapping[str, PartT]
            Fields that are not ``None``, in order.
        """
        parts: dict[str, PartT] = {}
        for part_field in fields(self):
            part: PartT | None = getattr(self, part_field.name)
            if part is not None:
                parts[part_field.name] = part
        return parts
