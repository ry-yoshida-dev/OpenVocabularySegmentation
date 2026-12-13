from typing import Protocol

import torch
from PIL import Image
from transformers import BatchEncoding


class Sam2FamilyProcessor(Protocol):
    """
    What the segmenters of SAM 2, EdgeTAM and the SAM 3 tracker use of their processors (``Sam2Processor`` and
    ``Sam3TrackerProcessor``).
    """

    def __call__(self, *, images: list[Image.Image], return_tensors: str) -> BatchEncoding:
        """
        Stretch and normalize images over the square model input.

        Parameters
        ----------
        images : list[Image.Image]
            RGB images.
        return_tensors : str
            Tensor type, ``"pt"``.

        Returns
        -------
        BatchEncoding
            ``pixel_values`` and ``original_sizes``.
        """
        ...

    def post_process_masks(
        self, masks: list[torch.Tensor], original_sizes: list[list[int]], *, binarize: bool
    ) -> list[torch.Tensor]:
        """
        Resize low-resolution masks to their images.

        Parameters
        ----------
        masks : list[torch.Tensor]
            Masks of each image, shape (M, 1, h, w).
        original_sizes : list[list[int]]
            ``(height, width)`` of each image.
        binarize : bool
            Whether to threshold the masks.

        Returns
        -------
        list[torch.Tensor]
            Masks of each image over the image, shape (M, 1, H, W).
        """
        ...

    def save_pretrained(self, save_directory: str) -> object:
        """
        Save the processor files.

        Parameters
        ----------
        save_directory : str
            Directory to write.

        Returns
        -------
        object
            Written files, unused.
        """
        ...
