import re
from dataclasses import dataclass, field
from typing import ClassVar, Self

import torch

from .tensor_layout import TensorLayout


@dataclass(frozen=True)
class TensorRule:
    """
    Where tensors of Meta's checkpoint go in the checkpoint layout of ``transformers``.

    Attributes
    ----------
    source : str
        Name in Meta's checkpoint. A placeholder such as ``{layer}`` stands for text without a dot.
    targets : tuple[str, ...]
        Names in the layout of ``transformers``, with the placeholders of ``source``.
    layout : TensorLayout
        How the source holds the weights of the targets.

    Raises
    ------
    ValueError
        If the number of targets does not fit the layout.
    """

    PROJECTION_NAMES: ClassVar[tuple[str, ...]] = ("q_proj", "k_proj", "v_proj")

    source: str
    targets: tuple[str, ...]
    layout: TensorLayout = TensorLayout.UNCHANGED
    _pattern: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.layout is TensorLayout.PROJECTIONS and len(self.targets) != len(self.PROJECTION_NAMES):
            raise ValueError(f"stacked projections have {len(self.PROJECTION_NAMES)} targets. got {self.targets}")
        # re.escape also escapes the braces.
        expression: str = re.sub(r"\\{(\w+)\\}", r"(?P<\1>[^.]+)", re.escape(self.source))
        object.__setattr__(self, "_pattern", re.compile(expression))

    @classmethod
    def renamed(cls, source: str, *targets: str) -> Self:
        """
        Build the rule of tensors that only have other names.

        Parameters
        ----------
        source : str
            Name in Meta's checkpoint.
        *targets : str
            Names in the layout of ``transformers``, each holding the tensor.

        Returns
        -------
        Self
            Rule.
        """
        return cls(source, targets)

    @classmethod
    def projections(cls, source: str, target: str) -> Self:
        """
        Build the rule of stacked query, key and value projections.

        Parameters
        ----------
        source : str
            Name in Meta's checkpoint.
        target : str
            Name in the layout of ``transformers``, with ``{projection}`` for the name of the projection.

        Returns
        -------
        Self
            Rule.
        """
        targets: tuple[str, ...] = tuple(target.replace("{projection}", name) for name in cls.PROJECTION_NAMES)
        return cls(source, targets, TensorLayout.PROJECTIONS)

    def is_for(self, name: str) -> bool:
        """
        Whether the rule covers a tensor.

        Parameters
        ----------
        name : str
            Name in Meta's checkpoint.

        Returns
        -------
        bool
            True if ``name`` matches ``source``.
        """
        return self._pattern.fullmatch(name) is not None

    def convert(self, name: str, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Give the weights a tensor holds, as views of it.

        Parameters
        ----------
        name : str
            Name in Meta's checkpoint.
        tensor : torch.Tensor
            Tensor of that name.

        Returns
        -------
        dict[str, torch.Tensor]
            Weights by their name in the layout of ``transformers``.

        Raises
        ------
        ValueError
            If the rule does not cover the name.
        """
        match: re.Match[str] | None = self._pattern.fullmatch(name)
        if match is None:
            raise ValueError(f"{name} does not match {self.source}")
        targets: list[str] = [target.format(**match.groupdict()) for target in self.targets]
        weights: tuple[torch.Tensor, ...]
        match self.layout:
            case TensorLayout.UNCHANGED | TensorLayout.ROWS:
                weights = (tensor,) * len(targets)
            case TensorLayout.PROJECTIONS:
                weights = tensor.chunk(len(targets))
            case TensorLayout.TRANSPOSED:
                weights = (tensor.T,)
            case TensorLayout.CLASS_TOKEN_FIRST:
                weights = (tensor[:, 1:],)
        return dict(zip(targets, weights, strict=True))
