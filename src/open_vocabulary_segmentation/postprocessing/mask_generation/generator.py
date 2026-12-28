from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import batched, groupby

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from image_container import ImageInput
from license_kit import LicenseExpression

from ...backends.promptable_segmenter import PromptableSegmenter
from ...preprocessing import CropBox, ImageCrop
from ...prompt import ObjectPrompt, PromptElement
from ...results import EncodedImage, MaskGenerationResult, ObjectSegmentationResult
from ..box_suppressor import BoxSuppressor
from ..crop_merger import CropMerger
from ..region_cleaner import RegionCleaner
from .options import MaskGenerationOptions


@dataclass(frozen=True, eq=False)
class AutomaticMaskGenerator:
    """
    Segments everything in an image with a promptable segmenter, following SAM's ``SamAutomaticMaskGenerator``.

    Works with every SAM-family promptable backend (SAM, SAM 2, SAM 3, EdgeTAM). Every crop of ``CropBox.layout`` is
    encoded once, in mini-batches shared by all images, and prompted with a grid of single points in batches of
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
        return self.generate_images([image])[0]

    def generate_images(self, images: Sequence[ImageInput]) -> list[MaskGenerationResult]:
        """
        Find every region of many images, encoding ``execution.batch_size`` crops of the segmenter settings at once.

        Parameters
        ----------
        images : Sequence[ImageInput]
            Input images.

        Returns
        -------
        list[MaskGenerationResult]
            One result per image, in input order.
        """
        results: list[MaskGenerationResult] = []
        for _, segmented_crops in groupby(self._segment_crops(images), key=lambda item: item[0].image_index):
            crops: list[ImageCrop] = []
            crop_results: list[MaskGenerationResult] = []
            for crop, crop_result in segmented_crops:
                crops.append(crop)
                crop_results.append(crop_result)
            results.append(self._postprocess(crops, crop_results))
        return results

    def _segment_crops(self, images: Sequence[ImageInput]) -> Iterator[tuple[ImageCrop, MaskGenerationResult]]:
        batch_size: int = self.segmenter.settings.execution.batch_size
        for crops in batched(
            ImageCrop.iterate(images, self.options.crop_layer_count, self.options.crop_overlap_ratio), batch_size
        ):
            encodings: list[EncodedImage] = self.segmenter.encode_images([crop.pixels for crop in crops])
            for crop, encoding in zip(crops, encodings, strict=True):
                yield crop, self._segment_crop(crop, encoding)

    def _segment_crop(self, crop: ImageCrop, encoding: EncodedImage) -> MaskGenerationResult:
        box: CropBox = crop.box
        grid: Float64Array = box.point_grid(self.options.points_per_side_of(box.layer_index))
        offset_xy: Float64Array = np.array([box.x_min, box.y_min], dtype=np.float64)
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
                & ~box.is_cutting(image_xyxy, crop.image_size)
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
            crop_xyxy=np.tile(box.xyxy.astype(np.float64), (sum(map(len, masks)), 1)),
            image_size=box.size,
        )
        return crop_result.select(
            BoxSuppressor.suppress(crop_result.pixel_xyxy, crop_result.scores, self.options.box_nms_threshold)
        )

    def _postprocess(
        self, crops: Sequence[ImageCrop], crop_results: Sequence[MaskGenerationResult]
    ) -> MaskGenerationResult:
        result: MaskGenerationResult = crop_results[0]
        if len(crops) > 1:
            result = CropMerger(self.options.crop_nms_threshold).merge(
                [crop.box for crop in crops], crop_results, crops[0].image_size
            )
        if self.options.minimum_region_area > 0:
            result = RegionCleaner(self.options.minimum_region_area, self.options.cleanup_nms_threshold).clean(result)
        return result
