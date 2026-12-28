import numpy as np
import pytest
from array_type import BoolArray
from PIL import Image
from stub_promptable import StubPromptableSegmenter, build_promptable_settings

from open_vocabulary_segmentation import (
    AutomaticMaskGenerator,
    ImageSize,
    MaskGenerationOptions,
    MaskGenerationResult,
    MaskGeneratorLoader,
    MaskGeneratorSettings,
    PromptableBackend,
)
from open_vocabulary_segmentation.postprocessing import CropMerger, RegionCleaner
from open_vocabulary_segmentation.preprocessing import CropBox

IMAGE_SIZE: ImageSize = ImageSize(width=64, height=48)


@pytest.fixture
def segmenter() -> StubPromptableSegmenter:
    return StubPromptableSegmenter(build_promptable_settings())


def test_crop_layout_covers_the_image_with_overlapping_crops() -> None:
    crops: list[CropBox] = CropBox.layout(IMAGE_SIZE, layer_count=2, overlap_ratio=512 / 1500)
    assert len(crops) == 1 + 4 + 16
    assert crops[0].xyxy.tolist() == [0, 0, 64, 48]
    covered: BoolArray = np.zeros((48, 64), dtype=np.bool_)
    for crop in crops[1:5]:
        assert crop.layer_index == 1
        covered[crop.y_min : crop.y_max, crop.x_min : crop.x_max] = True
    assert bool(covered.all())
    assert crops[1].xyxy.tolist() == [0, 0, 40, 32]
    assert crops[4].xyxy.tolist() == [24, 16, 64, 48]


def test_point_grid_and_cut_detection() -> None:
    crop: CropBox = CropBox(x_min=0, y_min=0, x_max=32, y_max=24, layer_index=1)
    grid = crop.point_grid(2)
    assert grid.tolist() == [[8, 6], [24, 6], [8, 18], [24, 18]]
    large_crop: CropBox = CropBox(x_min=0, y_min=0, x_max=60, y_max=60, layer_index=1)
    is_cut = large_crop.is_cutting(np.array([[0, 0, 59, 10], [0, 0, 5, 5]]), ImageSize(width=120, height=120))
    assert is_cut.tolist() == [True, False]
    whole: CropBox = CropBox.layout(IMAGE_SIZE, 0, 0.0)[0]
    assert not bool(whole.is_cutting(np.array([[0, 0, 64, 48]]), IMAGE_SIZE).any())
    with pytest.raises(ValueError, match="invalid crop"):
        CropBox(x_min=5, y_min=0, x_max=5, y_max=4, layer_index=0)


def test_region_cleaner_fills_holes_and_erases_islands() -> None:
    mask: BoolArray = np.zeros((20, 20), dtype=np.bool_)
    mask[2:15, 2:15] = True
    mask[5, 5] = False
    mask[18, 18] = True
    cleaner: RegionCleaner = RegionCleaner(minimum_area=5, iou_threshold=0.7)
    cleaned: BoolArray = cleaner.clean_mask(mask)
    assert bool(cleaned[5, 5]) and not bool(cleaned[18, 18])
    assert cleaner.clean_mask(cleaned) is cleaned
    lonely: BoolArray = np.zeros((10, 10), dtype=np.bool_)
    lonely[1, 1] = True
    assert bool(cleaner.clean_mask(lonely)[1, 1])
    diagonal: BoolArray = np.eye(10, dtype=np.bool_)
    assert cleaner.clean_mask(diagonal) is diagonal


def test_generation_options_validate() -> None:
    assert MaskGenerationOptions(points_per_side=32, crop_points_downscale_factor=2).points_per_side_of(2) == 8
    with pytest.raises(ValueError, match="points_per_side"):
        MaskGenerationOptions(points_per_side=0)
    with pytest.raises(ValueError, match="predicted_iou_threshold"):
        MaskGenerationOptions(predicted_iou_threshold=1.5)
    with pytest.raises(ValueError, match="crop_overlap_ratio"):
        MaskGenerationOptions(crop_overlap_ratio=1.0)


def test_generator_prompts_a_grid_and_deduplicates(segmenter: StubPromptableSegmenter) -> None:
    options: MaskGenerationOptions = MaskGenerationOptions(
        points_per_side=4, points_per_batch=5, predicted_iou_threshold=0.85, stability_score_threshold=0.9
    )
    result: MaskGenerationResult = AutomaticMaskGenerator(segmenter, options).generate(
        Image.new("RGB", (IMAGE_SIZE.width, IMAGE_SIZE.height))
    )
    assert segmenter.decoded_prompt_counts == [5, 5, 5, 1]
    assert len(result) == 16
    assert bool((result.scores >= 0.85).all())
    assert result.point_xy.shape == (16, 2)
    assert result.crop_xyxy[0].tolist() == [0, 0, 64, 48]


def test_generator_with_crops_and_region_cleanup(segmenter: StubPromptableSegmenter) -> None:
    options: MaskGenerationOptions = MaskGenerationOptions(
        points_per_side=2,
        predicted_iou_threshold=0.0,
        stability_score_threshold=0.0,
        crop_layer_count=1,
        minimum_region_area=4,
    )
    result: MaskGenerationResult = AutomaticMaskGenerator(segmenter, options).generate(
        Image.new("RGB", (IMAGE_SIZE.width, IMAGE_SIZE.height))
    )
    assert len(result) >= 1
    assert segmenter.embedded_batch_sizes == [2, 2, 1]


def test_images_share_encoder_batches_and_keep_their_masks(segmenter: StubPromptableSegmenter) -> None:
    options: MaskGenerationOptions = MaskGenerationOptions(
        points_per_side=2, predicted_iou_threshold=0.0, stability_score_threshold=0.0, crop_layer_count=1
    )
    generator: AutomaticMaskGenerator = AutomaticMaskGenerator(segmenter, options)
    images: list[Image.Image] = [Image.new("RGB", size) for size in ((64, 48), (40, 60), (64, 48))]
    results: list[MaskGenerationResult] = generator.generate_images(images)
    assert segmenter.embedded_batch_sizes == [2] * 7 + [1]
    assert [result.image_size for result in results] == [ImageSize.from_image(image) for image in images]
    for image, result in zip(images, results, strict=True):
        alone: MaskGenerationResult = generator.generate(image)
        assert np.array_equal(result.masks, alone.masks)
        assert np.array_equal(result.crop_xyxy, alone.crop_xyxy)
    assert generator.generate_images([]) == []


def test_cleaned_masks_are_deduplicated_by_the_larger_threshold() -> None:
    masks: BoolArray = np.zeros((2, 20, 20), dtype=np.bool_)
    masks[0, :10, :10] = True
    masks[0, 5, 5] = False
    masks[1, :10, :8] = True
    result: MaskGenerationResult = MaskGenerationResult(
        masks=masks,
        scores=np.array([0.9, 0.8]),
        stability_scores=np.array([0.9, 0.9]),
        point_xy=np.zeros((2, 2)),
        crop_xyxy=np.array([[0.0, 0.0, 20.0, 20.0]] * 2),
        image_size=ImageSize(width=20, height=20),
    )
    options: MaskGenerationOptions = MaskGenerationOptions(box_nms_threshold=0.7, crop_nms_threshold=0.9)
    assert options.cleanup_nms_threshold == 0.9
    assert len(RegionCleaner(5, options.cleanup_nms_threshold).clean(result)) == 2
    assert RegionCleaner(5, options.box_nms_threshold).clean(result).scores.tolist() == [0.8]


def test_generation_result_tools() -> None:
    masks: BoolArray = np.zeros((2, 10, 10), dtype=np.bool_)
    masks[0, :8, :8] = True
    masks[1, 2:4, 2:4] = True
    result: MaskGenerationResult = MaskGenerationResult(
        masks=masks,
        scores=np.array([0.9, 0.95]),
        stability_scores=np.array([0.97, 0.99]),
        point_xy=np.array([[1.0, 1.0], [3.0, 3.0]]),
        crop_xyxy=np.array([[0.0, 0.0, 10.0, 10.0]] * 2),
        image_size=ImageSize(width=10, height=10),
    )
    assert result.sort_by_area().areas.tolist() == [64, 4]
    assert result.sort_by_area(is_descending=False).areas.tolist() == [4, 64]
    assert result.sort_by_score().scores.tolist() == pytest.approx([0.95, 0.9])
    assert len(result.filter_by_area(10)) == 1
    assert int(result.instance_map()[3, 3]) == 1
    assert result[0].box.value.tolist() == [0, 0, 8, 8]
    assert result.boxes.value.shape == (2, 4)
    with pytest.raises(ValueError, match="must not be empty"):
        MaskGenerationResult(
            masks=np.zeros((1, 10, 10), dtype=np.bool_),
            scores=np.array([0.9]),
            stability_scores=np.array([0.9]),
            point_xy=np.zeros((1, 2)),
            crop_xyxy=np.zeros((1, 4)),
            image_size=ImageSize(width=10, height=10),
        )


def test_generator_rejects_backends_without_point_prompts() -> None:
    settings: MaskGeneratorSettings = MaskGeneratorSettings(
        segmenter=build_promptable_settings(backend=PromptableBackend.FLORENCE2)
    )
    with pytest.raises(ValueError, match="point prompts"):
        MaskGeneratorLoader.load(settings)


@pytest.mark.parametrize("size", [(1, 1), (2, 2), (5, 5), (1, 200), (3, 100), (100, 3)])
def test_crops_of_images_a_few_pixels_wide_cover_them(
    size: tuple[int, int], segmenter: StubPromptableSegmenter
) -> None:
    image_size: ImageSize = ImageSize(width=size[0], height=size[1])
    crops: list[CropBox] = CropBox.layout(image_size, layer_count=2, overlap_ratio=512 / 1500)
    for layer_index in (1, 2):
        covered: BoolArray = np.zeros((image_size.height, image_size.width), dtype=np.bool_)
        for crop in crops:
            if crop.layer_index == layer_index:
                covered[crop.y_min : crop.y_max, crop.x_min : crop.x_max] = True
        assert bool(covered.all())
    options: MaskGenerationOptions = MaskGenerationOptions(points_per_side=2, crop_layer_count=2)
    result: MaskGenerationResult = AutomaticMaskGenerator(segmenter, options).generate(Image.new("RGB", size))
    assert result.image_size == image_size


@pytest.mark.parametrize("score", [float("nan"), 1.5])
def test_scores_outside_the_unit_interval_are_refused(score: float) -> None:
    with pytest.raises(ValueError, match=r"scores must be in \[0, 1\]"):
        MaskGenerationResult(
            masks=np.ones((1, 48, 64), dtype=np.bool_),
            scores=np.array([score]),
            stability_scores=np.array([1.0]),
            point_xy=np.zeros((1, 2)),
            crop_xyxy=np.zeros((1, 4)),
            image_size=IMAGE_SIZE,
        )


def crop_result(box: CropBox, xyxy: tuple[int, int, int, int], score: float) -> MaskGenerationResult:
    x_min, y_min, x_max, y_max = xyxy
    masks: BoolArray = np.zeros((1, box.size.height, box.size.width), dtype=np.bool_)
    masks[0, y_min:y_max, x_min:x_max] = True
    return MaskGenerationResult(
        masks=masks,
        scores=np.array([score]),
        stability_scores=np.array([1.0]),
        point_xy=np.zeros((1, 2)),
        crop_xyxy=box.xyxy.astype(np.float64)[None],
        image_size=box.size,
    )


def test_a_region_found_in_two_crops_is_kept_from_the_smaller_one() -> None:
    whole: CropBox = CropBox(x_min=0, y_min=0, x_max=64, y_max=48, layer_index=0)
    corner: CropBox = CropBox(x_min=30, y_min=20, x_max=64, y_max=48, layer_index=1)
    results: list[MaskGenerationResult] = [
        crop_result(whole, (40, 30, 50, 40), score=0.9),
        crop_result(corner, (10, 10, 20, 19), score=0.6),
    ]
    merged: MaskGenerationResult = CropMerger(0.7).merge([whole, corner], results, IMAGE_SIZE)
    assert merged.scores.tolist() == [0.6]
    assert merged.pixel_xyxy.tolist() == [[40, 30, 50, 39]]
    assert len(CropMerger(0.95).merge([whole, corner], results, IMAGE_SIZE)) == 2


def test_masks_below_the_score_threshold_are_dropped_without_deduplication(segmenter: StubPromptableSegmenter) -> None:
    options: MaskGenerationOptions = MaskGenerationOptions(
        points_per_side=4, predicted_iou_threshold=0.85, stability_score_threshold=0.0, box_nms_threshold=1.0
    )
    result: MaskGenerationResult = AutomaticMaskGenerator(segmenter, options).generate(Image.new("RGB", (64, 48)))
    assert result.scores.tolist() == pytest.approx([0.9] * 16)


def test_masks_of_crops_lie_around_their_points_and_are_not_cut_by_the_crop(
    segmenter: StubPromptableSegmenter,
) -> None:
    image_size: ImageSize = ImageSize(width=320, height=320)
    options: MaskGenerationOptions = MaskGenerationOptions(
        points_per_side=8, crop_layer_count=1, predicted_iou_threshold=0.85, crop_nms_threshold=1.0
    )
    result: MaskGenerationResult = AutomaticMaskGenerator(segmenter, options).generate(Image.new("RGB", (320, 320)))
    assert len({tuple(xyxy) for xyxy in result.crop_xyxy.tolist()}) == 5
    for mask, (x, y), xyxy, (x_min, y_min, x_max, y_max) in zip(
        result.masks, result.point_xy.tolist(), result.pixel_xyxy, result.crop_xyxy.astype(int).tolist(), strict=True
    ):
        assert bool(mask[int(y), int(x)])
        crop: CropBox = CropBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max, layer_index=0)
        assert not bool(crop.is_cutting(xyxy, image_size).any())
