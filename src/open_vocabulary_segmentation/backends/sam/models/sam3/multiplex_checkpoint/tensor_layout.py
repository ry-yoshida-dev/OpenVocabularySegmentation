from enum import Enum, auto


class TensorLayout(Enum):
    """
    How a tensor of Meta's checkpoint holds the weights ``transformers`` expects.
    """

    UNCHANGED = auto()
    """The same tensor, for every target."""

    PROJECTIONS = auto()
    """Query, key and value projections of an attention stacked along the first axis, one target each."""

    TRANSPOSED = auto()
    """A matrix multiplied from the other side."""

    CLASS_TOKEN_FIRST = auto()
    """Position embeddings of shape (1, 1 + tokens, C) starting with that of a class token the model does not have."""

    ROWS = auto()
    """Some rows of the target, whose other rows are in the sources of the same rule, in the order of their names."""
