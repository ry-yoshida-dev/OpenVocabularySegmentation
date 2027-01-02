from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

import torch

from .tensor_layout import TensorLayout
from .tensor_names import TENSOR_RULES, TRACKER_TENSORS, UNUSED_TENSORS
from .tensor_rule import TensorRule


@dataclass(frozen=True)
class TensorConverter:
    """
    Converts the tensors of Meta's SAM 3.1 checkpoint to the checkpoint layout of ``transformers``.

    The weights are views of the tensors, apart from those put together of several, so a memory-mapped checkpoint stays
    on the disk.

    Attributes
    ----------
    rules : Sequence[TensorRule]
        Rules of the tensors to use.
    unused : Sequence[str]
        Name patterns of the tensors left out on purpose.
    """

    rules: Sequence[TensorRule] = TENSOR_RULES
    unused: Sequence[str] = (*UNUSED_TENSORS, *TRACKER_TENSORS)

    def convert(self, tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Convert a checkpoint.

        Parameters
        ----------
        tensors : Mapping[str, torch.Tensor]
            Tensors by their name in Meta's checkpoint.

        Returns
        -------
        dict[str, torch.Tensor]
            Weights by their name in the layout of ``transformers``.

        Raises
        ------
        ValueError
            If a tensor is neither used nor left out on purpose, or two tensors hold the same weight.
        """
        weights: dict[str, torch.Tensor] = {}
        rows: dict[str, list[torch.Tensor]] = {}
        unexpected: list[str] = []
        for name in sorted(tensors):
            rule: TensorRule | None = next((rule for rule in self.rules if rule.is_for(name)), None)
            if rule is None:
                if not any(fnmatchcase(name, pattern) for pattern in self.unused):
                    unexpected.append(name)
                continue
            for target, weight in rule.convert(name, tensors[name]).items():
                if rule.layout is TensorLayout.ROWS:
                    rows.setdefault(target, []).append(weight)
                elif target in weights:
                    raise ValueError(f"several tensors hold {target}, one of them {name}")
                else:
                    weights[target] = weight
        if unexpected:
            raise ValueError(f"{len(unexpected)} unexpected tensors in the SAM 3.1 checkpoint: {unexpected[:5]}")
        return weights | {target: torch.cat(parts) for target, parts in rows.items()}

    def unconverted(self, tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Give the tensors no rule covers and that some other model computes with.

        Parameters
        ----------
        tensors : Mapping[str, torch.Tensor]
            Tensors by their name in Meta's checkpoint.

        Returns
        -------
        dict[str, torch.Tensor]
            Tensors besides those of ``rules`` and ``UNUSED_TENSORS``, by the same names.
        """
        return {
            name: tensor
            for name, tensor in tensors.items()
            if not any(rule.is_for(name) for rule in self.rules)
            and not any(fnmatchcase(name, pattern) for pattern in UNUSED_TENSORS)
        }
