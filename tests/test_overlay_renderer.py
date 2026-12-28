import numpy as np
import pytest
from array_type import BoolArray
from image_container import ArrayImageContainer, ChannelOrder, ImageContainer
from PIL import Image

from open_vocabulary_segmentation import (
    ConceptFrame,
    ImageSize,
    MaskGenerationResult,
    MaskOverlayRenderer,
    ObjectPrompt,
    ObjectSegmentationResult,
    Prompt,
    SegmentationResult,
    TrackedFrame,
)

IMAGE_SIZE: ImageSize = ImageSize(width=20, height=10)


def build_result() -> SegmentationResult:
    masks: BoolArray = np.zeros((2, IMAGE_SIZE.height, IMAGE_SIZE.width), dtype=np.bool_)
    masks[0, 0:6, 0:8] = True
    masks[1, 4:10, 6:14] = True
    return SegmentationResult.from_masks(
        masks=masks,
        confidences=np.array([0.4, 0.9]),
        query_ids=np.array([0, 1]),
        prompt=Prompt.from_class_names(("cat", "dog")),
        image_size=IMAGE_SIZE,
    )


def test_render_tints_instances_with_class_colors() -> None:
    renderer: MaskOverlayRenderer = MaskOverlayRenderer(
        opacity=1.0, contour_thickness=0, palette=((255, 0, 0), (0, 0, 255))
    )
    image = ImageContainer.register(Image.new("RGB", (20, 10), (10, 10, 10)), ChannelOrder.RGB)
    rendered: ArrayImageContainer = renderer.render(image, build_result())
    assert rendered.channel_order is ChannelOrder.RGB
    assert rendered.value[1, 1].tolist() == [255, 0, 0]
    assert rendered.value[5, 7].tolist() == [0, 0, 255]
    assert rendered.value[0, 19].tolist() == [10, 10, 10]


def test_render_blends_and_outlines() -> None:
    renderer: MaskOverlayRenderer = MaskOverlayRenderer(opacity=0.5, contour_thickness=1, palette=((200, 0, 0),))
    image: ArrayImageContainer = ArrayImageContainer(
        value=np.zeros((10, 20, 3), dtype=np.uint8), channel_order=ChannelOrder.RGB
    )
    rendered: ArrayImageContainer = renderer.render(image, build_result())
    assert rendered.value[2, 2].tolist() == [100, 0, 0]
    assert rendered.value[0, 0].tolist() == [200, 0, 0]
    assert renderer.color_of(3) == (200, 0, 0)


def test_invalid_renderer_settings_raise() -> None:
    with pytest.raises(ValueError, match="opacity"):
        MaskOverlayRenderer(opacity=1.5)
    with pytest.raises(ValueError, match="contour_thickness"):
        MaskOverlayRenderer(contour_thickness=-1)
    with pytest.raises(ValueError, match="palette must have"):
        MaskOverlayRenderer(palette=())
    with pytest.raises(ValueError, match="color channels"):
        MaskOverlayRenderer(palette=((0, 0, 300),))


def build_canvas() -> ArrayImageContainer:
    return ArrayImageContainer(value=np.zeros((10, 20, 3), dtype=np.uint8), channel_order=ChannelOrder.RGB)


def test_render_objects_draws_masks_and_prompts() -> None:
    renderer: MaskOverlayRenderer = MaskOverlayRenderer(
        opacity=1.0, contour_thickness=0, palette=((255, 0, 0), (0, 0, 255)), point_radius=1
    )
    masks: BoolArray = np.zeros((2, 10, 20), dtype=np.bool_)
    masks[0, 0:5, 0:5] = True
    masks[1, 5:10, 10:20] = True
    result: ObjectSegmentationResult = ObjectSegmentationResult(
        masks=masks,
        scores=np.array([0.9, 0.8]),
        stability_scores=np.array([0.9, 0.9]),
        prompt_indices=np.array([0, 1]),
        prompts=(
            ObjectPrompt.from_coordinates(positive_points=[(2, 2)], negative_points=[(8, 2)]),
            ObjectPrompt.from_coordinates(box_xyxy=(10, 5, 19, 9)),
        ),
        mask_logits=(None, None),
        image_size=IMAGE_SIZE,
    )
    plain: ArrayImageContainer = renderer.render_objects(build_canvas(), result, is_prompt_drawn=False)
    assert plain.value[4, 4].tolist() == [255, 0, 0]
    assert plain.value[7, 15].tolist() == [0, 0, 255]
    with_prompts: ArrayImageContainer = renderer.render_objects(build_canvas(), result)
    assert with_prompts.value[2, 2].tolist() == list(renderer.positive_point_color)
    assert with_prompts.value[2, 8].tolist() == list(renderer.negative_point_color)
    assert with_prompts.value[5, 12].tolist() == [0, 0, 255]


def test_render_tracked_concepts_and_generated() -> None:
    renderer: MaskOverlayRenderer = MaskOverlayRenderer(
        opacity=1.0, contour_thickness=0, palette=((255, 0, 0), (0, 255, 0))
    )
    masks: BoolArray = np.zeros((1, 10, 20), dtype=np.bool_)
    masks[0, 0:3, 0:3] = True
    tracked: TrackedFrame = TrackedFrame(
        frame_index=0, object_ids=np.array([1]), masks=masks, presence_scores=np.array([1.0]), image_size=IMAGE_SIZE
    )
    assert renderer.render_tracked(build_canvas(), tracked).value[1, 1].tolist() == [0, 255, 0]
    concepts: ConceptFrame = ConceptFrame(
        frame_index=0, instances=build_result(), track_ids=np.array([2, 5]), tracker_scores=np.array([0.9, 0.8])
    )
    assert renderer.render_concepts(build_canvas(), concepts).value[1, 1].tolist() == [255, 0, 0]
    generated: MaskGenerationResult = MaskGenerationResult(
        masks=masks,
        scores=np.array([0.9]),
        stability_scores=np.array([0.9]),
        point_xy=np.zeros((1, 2)),
        crop_xyxy=np.zeros((1, 4)),
        image_size=IMAGE_SIZE,
    )
    assert renderer.render_generated(build_canvas(), generated).value[1, 1].tolist() == [255, 0, 0]
    with pytest.raises(ValueError, match="color_ids"):
        renderer.render_masks(build_canvas(), IMAGE_SIZE, masks, np.array([0, 1]), np.array([0]))
    with pytest.raises(ValueError, match="point_radius"):
        MaskOverlayRenderer(point_radius=0)


def test_overlapping_masks_are_blended_in_drawing_order() -> None:
    renderer: MaskOverlayRenderer = MaskOverlayRenderer(opacity=0.3, contour_thickness=0)
    masks: BoolArray = np.random.default_rng(0).random((4, 10, 20)) < 0.6
    pixels = np.random.default_rng(1).integers(0, 256, (10, 20, 3), dtype=np.uint8)
    color_ids = np.array([3, 12, 0, 7])
    drawing_order = np.array([2, 0, 3, 1])
    expected = pixels.astype(np.float64)
    for index in drawing_order:
        color = np.array(renderer.color_of(int(color_ids[index])), dtype=np.float64)
        expected[masks[index]] = 0.7 * expected[masks[index]] + 0.3 * color
    image: ArrayImageContainer = ArrayImageContainer(value=pixels, channel_order=ChannelOrder.RGB)
    rendered: ArrayImageContainer = renderer.render_masks(image, IMAGE_SIZE, masks, color_ids, drawing_order)
    np.testing.assert_array_equal(rendered.value, expected.round())


def test_outlines_cover_the_boundary_but_not_holes() -> None:
    renderer: MaskOverlayRenderer = MaskOverlayRenderer(opacity=0.0, contour_thickness=1, palette=((200, 0, 0),))
    mask: BoolArray = np.zeros((1, 10, 20), dtype=np.bool_)
    mask[0, 1:9, 2:18] = True
    mask[0, 4:6, 8:12] = False
    expected: BoolArray = np.zeros((10, 20), dtype=np.bool_)
    expected[1:9, 2:18] = True
    expected[2:8, 3:17] = False
    rendered = renderer.render_masks(build_canvas(), IMAGE_SIZE, mask, np.array([0]), np.array([0]))
    np.testing.assert_array_equal(rendered.value[:, :, 0], np.where(expected, 200, 0))


def test_render_without_masks_returns_the_image() -> None:
    pixels = np.random.default_rng(2).integers(0, 256, (10, 20, 3), dtype=np.uint8)
    image: ArrayImageContainer = ArrayImageContainer(value=pixels, channel_order=ChannelOrder.RGB)
    empty = np.zeros(0, dtype=np.int64)
    rendered = MaskOverlayRenderer().render_masks(
        image, IMAGE_SIZE, np.zeros((0, 10, 20), dtype=np.bool_), empty, empty
    )
    np.testing.assert_array_equal(rendered.value, pixels)
    assert not np.shares_memory(rendered.value, pixels)


def test_small_generated_regions_are_drawn_over_large_ones() -> None:
    renderer: MaskOverlayRenderer = MaskOverlayRenderer(
        opacity=1.0, contour_thickness=0, palette=((255, 0, 0), (0, 255, 0))
    )
    masks: BoolArray = np.zeros((2, 10, 20), dtype=np.bool_)
    masks[0, 2:4, 2:4] = True
    masks[1, 0:8, 0:8] = True
    generated: MaskGenerationResult = MaskGenerationResult(
        masks=masks,
        scores=np.array([0.9, 0.8]),
        stability_scores=np.array([0.9, 0.9]),
        point_xy=np.zeros((2, 2)),
        crop_xyxy=np.zeros((2, 4)),
        image_size=IMAGE_SIZE,
    )
    rendered: ArrayImageContainer = renderer.render_generated(build_canvas(), generated)
    assert rendered.value[3, 3].tolist() == [255, 0, 0]
    assert rendered.value[6, 6].tolist() == [0, 255, 0]
