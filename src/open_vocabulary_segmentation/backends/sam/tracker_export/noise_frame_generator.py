from typing import ClassVar

import numpy as np
from PIL import Image


class NoiseFrameGenerator:
    """
    Generates frames of uniform noise that exporters track through to record the inputs of the tracking parts.
    """

    SEED: ClassVar[int] = 0

    @classmethod
    def generate(cls, size: tuple[int, int], count: int) -> list[Image.Image]:
        """
        Generate the same noise frames on every call.

        Parameters
        ----------
        size : tuple[int, int]
            Width and height of the frames.
        count : int
            Number of frames.

        Returns
        -------
        list[Image.Image]
            RGB frames.
        """
        generator: np.random.Generator = np.random.default_rng(cls.SEED)
        width, height = size
        return [Image.fromarray(generator.integers(0, 255, (height, width, 3), dtype=np.uint8)) for _ in range(count)]
