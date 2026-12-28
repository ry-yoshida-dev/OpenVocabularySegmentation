from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from array_type import BoolArray, Float64Array, Int64Array
from image_tools import ImageSize
from license_kit import LicenseExpression
from PIL import Image
from torchvision.ops import batched_nms

from ..backends import PromptElement
from ..image import ImageInput, RgbConverter
from ..object_prompt import ObjectPrompt
from ..promptable import EncodedImage, PromptableSegmenter
from ..results import MaskGenerationResult, ObjectSegmentationResult
from .crop_box import CropBox
from .options import MaskGenerationOptions
from .region_cleaner import RegionCleaner


@dataclass(frozen=True, eq=False)
class AutomaticMaskGenerator:
    """
    Segments everything in an image with a promptable segmenter, following SAM's ``SamAutomaticMaskGenerator``.

    Works with every SAM-family promptable backend (SAM, SAM 2, SAM 3, EdgeTAM). For every crop of
    ``CropBox.layout`` the crop is encoded once and prompted with a grid of single points in batches of
    ``points_per_batch``. Masks below the predicted IoU or stability thresholds, empty masks and masks cut by an inner
    crop edge are dropped, the rest deduplicated by box NMS within the crop; kept masks are copied out of their batch
    so it is freed. With several crops, the boxes of all crops are deduplicated by NMS preferring masks of smaller
    crops before the survivors are placed in full-image masks. With ``minimum_region_area``, small holes and islands
    are removed and the masks changed by it lose ties in a final NMS.

    Attributes
    ----------
    segmenter : PromptableSegmenter
        Model prompted with the point grids.
    options : MaskGenerationOptions
        Grid, crop and filtering parameters.

    Raises
    ------
    ValueError
        If the segmenter does not accept point prompts.
    """

    segmenter: PromptableSegmenter
    options: MaskGenerationOptions

    def __post_init__(self) -> None:
        if PromptElement.POINT not in self.segmenter.supported_prompt_elements:
            raise ValueError(
                f"mask generation needs point prompts, which {type(self.segmenter).__name__} does not accept."
            )

    @property
    def license(self) -> LicenseExpression:
        """
        License of the weights of ``segmenter`` with the terms of their training datasets.

        Returns
        -------
        LicenseExpression
            License of ``segmenter``.
        """
        return self.segmenter.license

    def generate(self, image: ImageInput) -> MaskGenerationResult:
        """
        Find every region of an image.

        Parameters
        ----------
        image : ImageInput
            PIL image of any mode or ``image_container`` container of any channel order.

        Returns
        -------
        MaskGenerationResult
            Regions, unordered.
        """
        rgb_image: Image.Image = RgbConverter.from_input(image)
        image_size: ImageSize = ImageSize.from_image(rgb_image)
        crops: list[CropBox] = CropBox.layout(
            image_size, self.options.crop_layer_count, self.options.crop_overlap_ratio
        )
        crop_results: list[MaskGenerationResult] = [self._segment_crop(rgb_image, crop, image_size) for crop in crops]
        result: MaskGenerationResult = (
            crop_results[0] if len(crops) == 1 else self._merge_crops(crops, crop_results, image_size)
        )
        if self.options.minimum_region_area > 0 and len(result):
            result = self._remove_small_regions(result)
        return result

    def generate_images(self, images: Sequence[ImageInput]) -> list[MaskGenerationResult]:
        """
        Find every region of many images.

        Parameters
        ----------
        images : Sequence[ImageInput]
            Input images.

        Returns
        -------
        list[MaskGenerationResult]
            One result per image, in input order.
        """
        return [self.generate(image) for image in images]

    def _segment_crop(self, image: Image.Image, crop: CropBox, image_size: ImageSize) -> MaskGenerationResult:
        crop_image: Image.Image = image.crop((crop.x_min, crop.y_min, crop.x_max, crop.y_max))
        encoding: EncodedImage = self.segmenter.encode(crop_image)
        grid: Float64Array = crop.point_grid(self.options.points_per_side_of(crop.layer_index))
        offset_xy: Float64Array = np.array([crop.x_min, crop.y_min], dtype=np.float64)
        masks: list[BoolArray] = []
        scores: list[Float64Array] = []
        stability_scores: list[Float64Array] = []
        point_xy: list[Float64Array] = []
        for start in range(0, len(grid), self.options.points_per_batch):
            batch: Float64Array = grid[start : start + self.options.points_per_batch]
            prompts: list[ObjectPrompt] = [
                ObjectPrompt.from_coordinates(positive_points=[(float(x), float(y))]) for x, y in batch
            ]
            result: ObjectSegmentationResult = self.segmenter.segment(encoding, prompts, self.options.mask_output)
            image_xyxy: Int64Array = result.pixel_xyxy + np.tile(offset_xy.astype(np.int64), 2)
            is_kept: BoolArray = (
                (result.scores >= self.options.predicted_iou_threshold)
                & (result.stability_scores >= self.options.stability_score_threshold)
                & ~result.is_empty_mask
                & ~crop.is_cutting(image_xyxy, image_size)
            )
            # Boolean indexing copies the kept masks out of their batch, so the batch is freed.
            masks.append(result.masks[is_kept])
            scores.append(result.scores[is_kept])
            stability_scores.append(result.stability_scores[is_kept])
            point_xy.append(batch[result.prompt_indices[is_kept]] + offset_xy)
        crop_result: MaskGenerationResult = MaskGenerationResult(
            masks=np.concatenate(masks),
            scores=np.concatenate(scores),
            stability_scores=np.concatenate(stability_scores),
            point_xy=np.concatenate(point_xy),
            crop_xyxy=np.tile(crop.xyxy.astype(np.float64), (sum(map(len, masks)), 1)),
            image_size=ImageSize.from_image(crop_image),
        )
        return crop_result.select(
            self._box_nms(crop_result.pixel_xyxy, crop_result.scores, self.options.box_nms_threshold)
        )

    def _merge_crops(
        self, crops: Sequence[CropBox], crop_results: Sequence[MaskGenerationResult], image_size: ImageSize
    ) -> MaskGenerationResult:
        crop_indices: Int64Array = np.repeat(np.arange(len(crops)), [len(result) for result in crop_results])
        image_xyxy: Int64Array = np.concatenate(
            [
                result.pixel_xyxy + np.array([crop.x_min, crop.y_min, crop.x_min, crop.y_min], dtype=np.int64)
                for crop, result in zip(crops, crop_results, strict=True)
            ]
        )
        crop_preferences: Float64Array = np.array([1.0 / crop.area for crop in crops], dtype=np.float64)
        kept_indices: Int64Array = np.sort(
            self._box_nms(image_xyxy, crop_preferences[crop_indices], self.options.crop_nms_threshold)
        )
        crop_masks: list[BoolArray] = [mask for result in crop_results for mask in result.masks]
        masks: BoolArray = np.zeros((len(kept_indices), image_size.height, image_size.width), dtype=np.bool_)
        for position, index in enumerate(kept_indices.tolist()):
            crop: CropBox = crops[int(crop_indices[index])]
            masks[position, crop.y_min : crop.y_max, crop.x_min : crop.x_max] = crop_masks[index]
        return MaskGenerationResult(
            masks=masks,
            scores=np.concatenate([result.scores for result in crop_results])[kept_indices],
            stability_scores=np.concatenate([result.stability_scores for result in crop_results])[kept_indices],
            point_xy=np.concatenate([result.point_xy for result in crop_results])[kept_indices],
            crop_xyxy=np.concatenate([result.crop_xyxy for result in crop_results])[kept_indices],
            image_size=image_size,
        )

    def _remove_small_regions(self, result: MaskGenerationResult) -> MaskGenerationResult:
        cleaner: RegionCleaner = RegionCleaner(self.options.minimum_region_area)
        cleaned_masks: list[BoolArray] = []
        is_unchanged: list[bool] = []
        for mask in result.masks:
            cleaned: BoolArray = cleaner.clean(mask)
            cleaned_masks.append(cleaned)
            is_unchanged.append(cleaned is mask)
        masks: BoolArray = np.stack(cleaned_masks)
        is_filled: BoolArray = masks.any(axis=(1, 2))
        cleaned_result: MaskGenerationResult = MaskGenerationResult(
            masks=masks[is_filled],
            scores=result.scores[is_filled],
            stability_scores=result.stability_scores[is_filled],
            point_xy=result.point_xy[is_filled],
            crop_xyxy=result.crop_xyxy[is_filled],
            image_size=result.image_size,
        )
        preference: Float64Array = np.array(is_unchanged, dtype=np.float64)[is_filled]
        return cleaned_result.select(
            self._box_nms(cleaned_result.pixel_xyxy, preference, self.options.box_nms_threshold)
        )

    @staticmethod
    def _box_nms(pixel_xyxy: Int64Array, scores: Float64Array, iou_threshold: float) -> Int64Array:
        kept: torch.Tensor = batched_nms(
            torch.from_numpy(pixel_xyxy.astype(np.float32)).reshape(-1, 4),
            torch.from_numpy(scores.astype(np.float32)),
            torch.zeros(len(scores), dtype=torch.int64),
            iou_threshold,
        )
        return kept.numpy().astype(np.int64)
