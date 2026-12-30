from functools import cached_property

import torch

from .network import FrameFeatures, MultiplexTrackerModel


class FrameEncoding:
    """
    Image features of one frame, each computed when it is first needed.
    """

    def __init__(self, model: MultiplexTrackerModel, pixels: torch.Tensor, storage_device: torch.device) -> None:
        """
        Parameters
        ----------
        model : MultiplexTrackerModel
            Model to encode the frame with.
        pixels : torch.Tensor
            Preprocessed frame on the device of the model, shape (1, 3, S, S).
        storage_device : torch.device
            Device the memory is kept on.
        """
        self._model: MultiplexTrackerModel = model
        self._backbone_features: torch.Tensor = model.prompting.encode_image(pixels)
        self._storage_device: torch.device = storage_device

    @cached_property
    def prompting(self) -> FrameFeatures:
        """
        Features objects are prompted on.

        Returns
        -------
        FrameFeatures
            Features on the device of the model.
        """
        return self._model.prompting.features_of(self._backbone_features)

    @cached_property
    def propagation(self) -> FrameFeatures:
        """
        Features objects are tracked on.

        Returns
        -------
        FrameFeatures
            Features on the device of the model.
        """
        return self._model.propagation.features_of(self._backbone_features)

    @cached_property
    def remembered_embedding(self) -> torch.Tensor:
        """
        Embedding of ``propagation`` as every bucket remembers it.

        Returns
        -------
        torch.Tensor
            Features on the storage device, shape (1, C, H, W).
        """
        return self.propagation.embedding.to(self._storage_device)
