from collections.abc import Callable, Sequence
from typing import cast

import numpy as np
import pytest
from array_type import BoolArray, FloatArray
from geometry import Box2DFormat, Boxes2D
from image_container import BinaryImage, ChannelOrder, ImageContainer, ImageInput
from license_kit import License
from model_downloader import WeightsSettings
from PIL import Image
from stub_promptable import StubPromptableSegmenter, build_promptable_settings
from stub_sam3 import StubSam3
from test_segmenter import StubSegmenter, build_settings
from test_video_tracking import StubConceptTracker, StubObjectTracker, StubObjectTrackingSession, build_tracker
from transformers import Sam3Processor

from open_vocabulary_segmentation import (
    AutomaticMaskGenerator,
    ConceptTrackerSettings,
    MaskGenerationOptions,
    ObjectPrompt,
    ObjectTrackingSession,
    Prompt,
    VisualQuery,
    VisualReference,
)
from open_vocabulary_segmentation.backends.sam.models.sam3 import PromptEncoder

type Reader = Callable[[ImageInput, pytest.MonkeyPatch], Image.Image]


def first_received(
    monkeypatch: pytest.MonkeyPatch, owner: type, method_name: str, image_position: int, call: Callable[[], object]
) -> Image.Image:
    """First image ``owner.method_name`` receives, alone or in a sequence, while ``call`` runs."""
    received: list[Image.Image] = []
    original: Callable[..., object] = getattr(owner, method_name)

    def record(*arguments: object) -> object:
        images: object = arguments[image_position]
        received.append(images if isinstance(images, Image.Image) else cast(Sequence[Image.Image], images)[0])
        return original(*arguments)

    monkeypatch.setattr(owner, method_name, record)
    call()
    return received[0]


def read_by_segmenter(image: ImageInput, monkeypatch: pytest.MonkeyPatch) -> Image.Image:
    segmenter: StubSegmenter = StubSegmenter(build_settings())
    prompt: Prompt = Prompt.from_class_names(("cat", "dog"))
    return first_received(
        monkeypatch, StubSegmenter, "_segment_mini_batch", 1, lambda: segmenter.segment(image, prompt)
    )


def read_by_encoding(image: ImageInput, monkeypatch: pytest.MonkeyPatch) -> Image.Image:
    segmenter: StubPromptableSegmenter = StubPromptableSegmenter(build_promptable_settings())
    return first_received(
        monkeypatch, StubPromptableSegmenter, "_preprocess", 1, lambda: segmenter.encode_images([image])
    )


def read_by_promptable_segmenter(image: ImageInput, monkeypatch: pytest.MonkeyPatch) -> Image.Image:
    segmenter: StubPromptableSegmenter = StubPromptableSegmenter(build_promptable_settings())
    prompts: list[ObjectPrompt] = [ObjectPrompt.from_coordinates(positive_points=[(1, 1)])]
    return first_received(
        monkeypatch, StubPromptableSegmenter, "_preprocess", 1, lambda: segmenter.segment(image, prompts)
    )


def read_by_appearance_learning(image: ImageInput, monkeypatch: pytest.MonkeyPatch) -> Image.Image:
    segmenter: StubPromptableSegmenter = StubPromptableSegmenter(build_promptable_settings())
    mask: BoolArray = np.ones((16, 16), dtype=np.bool_)
    return first_received(
        monkeypatch,
        StubPromptableSegmenter,
        "_preprocess",
        1,
        lambda: segmenter.learn_appearance(image, BinaryImage(value=mask)),
    )


def read_by_mask_generator(image: ImageInput, monkeypatch: pytest.MonkeyPatch) -> Image.Image:
    generator: AutomaticMaskGenerator = AutomaticMaskGenerator(
        StubPromptableSegmenter(build_promptable_settings()), MaskGenerationOptions(points_per_side=1)
    )
    return first_received(monkeypatch, StubPromptableSegmenter, "_preprocess", 1, lambda: generator.generate(image))


def read_by_object_tracker(image: ImageInput, monkeypatch: pytest.MonkeyPatch) -> Image.Image:
    tracker: StubObjectTracker = build_tracker()
    return first_received(monkeypatch, StubObjectTracker, "_start_offline", 1, lambda: tracker.start_session([image]))


def read_by_concept_tracker(image: ImageInput, monkeypatch: pytest.MonkeyPatch) -> Image.Image:
    tracker: StubConceptTracker = StubConceptTracker(
        ConceptTrackerSettings(weights=WeightsSettings(name="stub")), License.MIT
    )
    prompt: Prompt = Prompt.from_class_names(("car",))
    return first_received(
        monkeypatch, StubConceptTracker, "_start_offline", 1, lambda: tracker.start_session([image], prompt)
    )


def read_by_stream(image: ImageInput, monkeypatch: pytest.MonkeyPatch) -> Image.Image:
    session: ObjectTrackingSession = build_tracker().start_stream()
    return first_received(monkeypatch, StubObjectTrackingSession, "_track_next", 1, lambda: session.track_next(image))


def read_by_visual_query(image: ImageInput, monkeypatch: pytest.MonkeyPatch) -> Image.Image:
    assert isinstance(image, Image.Image)
    stub: StubSam3 = StubSam3()
    encoder: PromptEncoder = PromptEncoder(stub.parts, cast(Sam3Processor, stub))
    boxes: Boxes2D[FloatArray] = Boxes2D.register(value=np.array([[0.0, 0.0, 4.0, 4.0]]), box2d_format=Box2DFormat.XYXY)
    prompt: Prompt = Prompt({"car": (VisualQuery((VisualReference(image=image, boxes=boxes),)),)})
    return first_received(monkeypatch, PromptEncoder, "encode_images", 1, lambda: encoder.encode(prompt))


READERS: tuple[Reader, ...] = (
    read_by_segmenter,
    read_by_encoding,
    read_by_promptable_segmenter,
    read_by_appearance_learning,
    read_by_mask_generator,
    read_by_object_tracker,
    read_by_concept_tracker,
    read_by_stream,
    read_by_visual_query,
)


@pytest.mark.parametrize("read", READERS)
def test_high_bit_depth_grayscale_is_stretched(read: Reader, monkeypatch: pytest.MonkeyPatch) -> None:
    depth: np.ndarray = np.full((16, 16), 1000, dtype=np.uint16)
    depth[0, 1:3] = [11000, 41000]
    image: Image.Image = read(Image.fromarray(depth), monkeypatch)
    assert image.mode == "RGB"
    assert np.asarray(image)[0, :3, 0].tolist() == [0, 64, 255]


@pytest.mark.parametrize("read", [reader for reader in READERS if reader is not read_by_visual_query])
def test_containers_are_read_in_their_channel_order(read: Reader, monkeypatch: pytest.MonkeyPatch) -> None:
    bgr: np.ndarray = np.zeros((16, 16, 3), dtype=np.uint8)
    bgr[..., 0] = 255
    image: Image.Image = read(ImageContainer.register(bgr, ChannelOrder.BGR), monkeypatch)
    assert np.asarray(image)[0, 0].tolist() == [0, 0, 255]
