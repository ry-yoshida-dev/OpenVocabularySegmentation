import pytest
import torch
from license_kit import License
from PIL import Image
from stub_promptable import build_promptable_settings

from open_vocabulary_segmentation import EncodedImage, ImageSize, MaskOutput, ObjectPrompt, PromptableBackend
from open_vocabulary_segmentation.backends.florence2 import Florence2Engine, Florence2PromptableSegmenter
from open_vocabulary_segmentation.preprocessing import ModelInputPlacement

INPUT_SIZE: int = 16


@pytest.mark.parametrize("mask_output", [MaskOutput.BEST_OF_MULTIPLE, MaskOutput.ALL_CANDIDATES])
def test_outputs_choosing_among_candidates_are_refused(mask_output: MaskOutput) -> None:
    segmenter: Florence2PromptableSegmenter = Florence2PromptableSegmenter(
        settings=build_promptable_settings(PromptableBackend.FLORENCE2),
        weights_name="stub",
        license=License.MIT,
        engine=object.__new__(Florence2Engine),  # refused before the engine, which has no model here, runs
    )
    encoding: EncodedImage = EncodedImage(
        features=(torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE),),
        placement=ModelInputPlacement.stretched(ImageSize(width=32, height=32), INPUT_SIZE),
        backend=PromptableBackend.FLORENCE2,
        weights_name="stub",
    )
    with pytest.raises(ValueError, match="writes one mask per box"):
        segmenter.segment(encoding, [ObjectPrompt.from_coordinates(box_xyxy=(0, 0, 8, 8))], mask_output)


def test_an_unsupported_output_is_refused_before_the_image_is_encoded() -> None:
    segmenter: Florence2PromptableSegmenter = Florence2PromptableSegmenter(
        settings=build_promptable_settings(PromptableBackend.FLORENCE2),
        weights_name="stub",
        license=License.MIT,
        engine=object.__new__(Florence2Engine),  # encoding with it would fail with an AttributeError
    )
    with pytest.raises(ValueError, match="writes one mask per box"):
        segmenter.segment(
            Image.new("RGB", (32, 32)),
            [ObjectPrompt.from_coordinates(box_xyxy=(0, 0, 8, 8))],
            MaskOutput.ALL_CANDIDATES,
        )
