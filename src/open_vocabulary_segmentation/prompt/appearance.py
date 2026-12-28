from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from array_type import Float32Array

if TYPE_CHECKING:
    # The backends read this package to tell which prompts they take.
    from ..backends import PromptableBackend


@dataclass(frozen=True, eq=False)
class ObjectAppearance:
    """
    Appearance of one object learned from a reference image and its mask, the training-free personalization of
    PerSAM.

    The embedding is the mean image embedding under the reference mask. On another image it guides the mask decoder
    towards the object: the cross-attention from the prompt tokens to the image is biased by the similarity of each
    image location to the embedding (target-guided attention), and the embedding is added to the prompt tokens
    before every decoder layer (target-semantic prompting). It lives in the embedding space of the checkpoint that
    learned it, so it is only valid for the same checkpoint; it transfers to images of any size.

    Attributes
    ----------
    embedding : Float32Array
        Mean image embedding of the object, shape (C,).
    backend : PromptableBackend
        Family of the model that learned the appearance.
    weights_name : str
        Name of the weights that learned the appearance.

    Raises
    ------
    ValueError
        If the embedding is not a non-empty, finite, one-dimensional array.
    """

    embedding: Float32Array
    backend: "PromptableBackend"
    weights_name: str

    def __post_init__(self) -> None:
        if self.embedding.ndim != 1 or not self.embedding.size:
            raise ValueError(f"embedding must have shape (C,). got {self.embedding.shape}")
        if not bool(np.isfinite(self.embedding).all()):
            raise ValueError("embedding must be finite.")
        object.__setattr__(self, "embedding", np.ascontiguousarray(self.embedding, dtype=np.float32))

    def is_compatible_with(self, backend: "PromptableBackend", weights_name: str) -> bool:
        """
        Check whether the appearance can guide a model.

        Parameters
        ----------
        backend : PromptableBackend
            Family of the model to guide.
        weights_name : str
            Name of the weights of the model to guide.

        Returns
        -------
        bool
            True if the appearance comes from the same checkpoint.
        """
        return self.backend is backend and self.weights_name == weights_name
