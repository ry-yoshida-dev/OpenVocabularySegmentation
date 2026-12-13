from typing import ClassVar

from .graph_module import SegmenterGraphModule


class ImageEncoderGraph(SegmenterGraphModule):
    """
    Image encoder graph of a SAM-family model: ``pixel_values`` of a mini-batch in, the image features out, with a
    dynamic batch size.

    Subclasses set ``OUTPUT_NAMES`` and return the features in that order.
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]] = ("pixel_values",)
    OUTPUT_NAMES: ClassVar[tuple[str, ...]]
    BATCH_AXIS: ClassVar[str] = "batch"

    @property
    def input_names(self) -> tuple[str, ...]:
        return self.INPUT_NAMES

    @property
    def output_names(self) -> tuple[str, ...]:
        return self.OUTPUT_NAMES

    @property
    def dynamic_axes(self) -> dict[str, dict[int, str]]:
        return {name: {0: self.BATCH_AXIS} for name in self.INPUT_NAMES}
