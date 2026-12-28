import numpy as np
import pytest
import torch
from array_type import BoolArray
from torch.nn import functional

from open_vocabulary_segmentation import ImageSize
from open_vocabulary_segmentation.postprocessing import MaskBinarizer

IMAGE_SIZE: ImageSize = ImageSize(width=50, height=30)


def test_chunks_equal_one_interpolation_and_stay_small(monkeypatch: pytest.MonkeyPatch) -> None:
    values: torch.Tensor = torch.randn(
        MaskBinarizer.CHUNK_SIZE * 2 + 3, 8, 8, generator=torch.Generator().manual_seed(0)
    )
    expected: BoolArray = (
        functional.interpolate(values[:, None], size=(30, 50), mode="bilinear", align_corners=False)[:, 0] > 0.1
    ).numpy()
    chunk_sizes: list[int] = []
    interpolate = functional.interpolate

    def recorded(chunk: torch.Tensor, size: tuple[int, int], mode: str, align_corners: bool) -> torch.Tensor:
        chunk_sizes.append(len(chunk))
        return interpolate(chunk, size=size, mode=mode, align_corners=align_corners)

    monkeypatch.setattr(functional, "interpolate", recorded)
    assert np.array_equal(MaskBinarizer.upscaled(values, IMAGE_SIZE, 0.1), expected)
    assert chunk_sizes == [8, 8, 3]


def test_no_masks_give_an_empty_stack_of_the_image_size() -> None:
    assert MaskBinarizer.upscaled(torch.zeros(0, 8, 8), IMAGE_SIZE, 0.0).shape == (0, 30, 50)
