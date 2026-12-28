from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from array_type import BoolArray, Float32Array, Float64Array
from image_tools import ImageSize
from torch.nn import functional


@dataclass(frozen=True)
class ModelInputPlacement:
    """
    Placement of a source image inside the square input of a promptable model.

    The image is resized to ``resized_size`` and placed at the top-left corner of a ``input_size`` square, padded
    below and to the right: SAM keeps the aspect ratio and pads, SAM 2 and SAM 3 stretch the image over the whole
    square. Prompts are mapped from image pixels into the model input.

    Attributes
    ----------
    image_size : ImageSize
        Size of the source image.
    resized_size : ImageSize
        Size of the resized image inside the model input.
    input_size : int
        Side of the square model input in pixels.

    Raises
    ------
    ValueError
        If the resized image does not fit into the model input.
    """

    MASK_PROMPT_LOGIT: ClassVar[float] = 10.0

    image_size: ImageSize
    resized_size: ImageSize
    input_size: int

    def __post_init__(self) -> None:
        if self.resized_size.width > self.input_size or self.resized_size.height > self.input_size:
            raise ValueError(
                f"resized size ({self.resized_size.width}, {self.resized_size.height}) must fit into the "
                + f"{self.input_size} model input."
            )

    @classmethod
    def stretched(cls, image_size: ImageSize, input_size: int) -> "ModelInputPlacement":
        """
        Placement of an image stretched over the whole square, as every family but SAM preprocesses it.

        Parameters
        ----------
        image_size : ImageSize
            Size of the source image.
        input_size : int
            Side of the square model input in pixels.

        Returns
        -------
        ModelInputPlacement
            Placement without padding.
        """
        return cls(
            image_size=image_size,
            resized_size=ImageSize(width=input_size, height=input_size),
            input_size=input_size,
        )

    @property
    def scale_xy(self) -> Float64Array:
        """
        Factors mapping image pixels to model input pixels.

        Returns
        -------
        Float64Array
            ``(scale_x, scale_y)``, shape (2,).
        """
        return np.array(
            [
                self.resized_size.width / self.image_size.width,
                self.resized_size.height / self.image_size.height,
            ],
            dtype=np.float64,
        )

    def to_model_xy(self, point_xy: Float64Array) -> Float64Array:
        """
        Map points from image pixels to model input pixels.

        Parameters
        ----------
        point_xy : Float64Array
            ``(x, y)`` image pixels, shape (..., 2).

        Returns
        -------
        Float64Array
            ``(x, y)`` model input pixels, same shape.
        """
        return point_xy * self.scale_xy

    def to_model_xyxy(self, xyxy: Float64Array) -> Float64Array:
        """
        Map XYXY boxes from image pixels to model input pixels.

        Parameters
        ----------
        xyxy : Float64Array
            Boxes in image pixels, shape (..., 4).

        Returns
        -------
        Float64Array
            Boxes in model input pixels, same shape.
        """
        return xyxy * np.tile(self.scale_xy, 2)

    def to_mask_logits(self, mask: BoolArray, mask_input_size: int) -> Float32Array:
        """
        Turn a binary mask of the image into low-resolution mask logits in the model input.

        Inside pixels of the ``to_mask_coverage`` grid map to ``+MASK_PROMPT_LOGIT``, outside pixels to
        ``-MASK_PROMPT_LOGIT``, with a smooth transition along the boundary.

        Parameters
        ----------
        mask : BoolArray
            Mask of the source image, shape (H, W).
        mask_input_size : int
            Side of the model's mask prompt, e.g. 256 for SAM.

        Raises
        ------
        ValueError
            If the mask does not cover the source image.

        Returns
        -------
        Float32Array
            Mask logits, shape (mask_input_size, mask_input_size).
        """
        coverage: Float32Array = self.to_mask_coverage(mask, mask_input_size)
        return ((coverage * 2.0 - 1.0) * self.MASK_PROMPT_LOGIT).astype(np.float32)

    def to_mask_coverage(self, mask: BoolArray, grid_size: int) -> Float32Array:
        """
        Fraction of every cell of a square grid over the model input that a binary mask of the image covers.

        The mask is resized like the image, padded like the image and downsampled to the grid with antialiasing, so
        the boundary is smoothed over neighboring cells while the covered area is kept.

        Parameters
        ----------
        mask : BoolArray
            Mask of the source image, shape (H, W).
        grid_size : int
            Side of the grid, e.g. the mask prompt or the image embedding.

        Raises
        ------
        ValueError
            If the mask does not cover the source image.

        Returns
        -------
        Float32Array
            Coverage in ``[0, 1]``, shape (grid_size, grid_size).
        """
        if mask.shape != (self.image_size.height, self.image_size.width):
            raise ValueError(
                f"mask must have shape ({self.image_size.height}, {self.image_size.width}). got {mask.shape}"
            )
        values: torch.Tensor = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))[None, None]
        resized: torch.Tensor = functional.interpolate(
            values,
            size=(self.resized_size.height, self.resized_size.width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        padded: torch.Tensor = functional.pad(
            resized, (0, self.input_size - self.resized_size.width, 0, self.input_size - self.resized_size.height)
        )
        downsampled: torch.Tensor = functional.interpolate(
            padded, size=(grid_size, grid_size), mode="bilinear", align_corners=False, antialias=True
        )
        return downsampled[0, 0].clamp(0.0, 1.0).numpy().astype(np.float32)
