from dataclasses import dataclass

from array_type import BoolArray, Int64Array


@dataclass(frozen=True)
class AreaRange:
    """
    Range of mask areas a result is filtered by.

    Attributes
    ----------
    minimum_area : int
        Minimum number of pixels, inclusive.
    maximum_area : int | None
        Maximum number of pixels, inclusive; ``None`` sets no upper bound.

    Raises
    ------
    ValueError
        If ``minimum_area`` is negative or exceeds ``maximum_area``.
    """

    minimum_area: int
    maximum_area: int | None = None

    def __post_init__(self) -> None:
        if self.minimum_area < 0:
            raise ValueError(f"minimum_area must not be negative. got {self.minimum_area}")
        if self.maximum_area is not None and self.maximum_area < self.minimum_area:
            raise ValueError(
                f"maximum_area must be at least minimum_area. got {self.maximum_area} < {self.minimum_area}"
            )

    def contains(self, areas: Int64Array) -> BoolArray:
        """
        Whether each area lies in the range.

        Parameters
        ----------
        areas : Int64Array
            Pixel counts, shape (N,).

        Returns
        -------
        BoolArray
            Shape (N,).
        """
        is_within: BoolArray = areas >= self.minimum_area
        if self.maximum_area is not None:
            is_within &= areas <= self.maximum_area
        return is_within
