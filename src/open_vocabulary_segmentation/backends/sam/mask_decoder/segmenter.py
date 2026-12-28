from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Self, cast, override

import numpy as np
import torch
from array_type import BoolArray, Float32Array, Float64Array, Int64Array
from geometry import Points2D
from image_tools import ImageSize
from inference_engine import ModelRuntime, RuntimeKind, TorchDevicePlacement
from PIL import Image
from torch.nn import functional
from transformers import ProcessorMixin

from ....backends import PromptableBackend
from ....loading.checkpoint import Checkpoint
from ....preprocessing import ModelInputPlacement
from ....prompt import MaskLogits, MaskOutput, ObjectAppearance, ObjectPrompt, PromptElement
from ....results import EncodedImage, ObjectSegmentationResult
from ....settings import PromptableSegmenterSettings
from ...promptable_segmenter import PromptableSegmenter
from ..parts import SegmenterModule
from .appearance_guidance import AppearanceGuidance
from .decoded_masks import DecodedMasks
from .parts import MaskDecoderParts
from .prompt_arrays import PromptArrays


@dataclass(eq=False)
class MaskDecoderSegmenter[ProcessorT: ProcessorMixin](PromptableSegmenter):
    """
    Base of SAM-family segmenters: an image encoder part run once per image and a light prompt encoder and mask
    decoder part run per prompt pass, by PyTorch, ONNX Runtime or a Triton server (``MaskDecoderParts``).

    Prompts of one image are grouped by their elements and point count, and every group is decoded in passes of at most
    ``settings.decode_batch_size`` prompts without padding, so batching never changes a mask; prompts with a mask
    are decoded one at a time. ``MaskOutput`` selects the single-mask or three-mask head per group. Mask logits are
    upscaled to the image ``UPSCALE_CHUNK_SIZE`` masks at a time, binarized at ``MASK_THRESHOLD`` and scored for
    stability, the IoU of the masks binarized ``STABILITY_OFFSET`` above and below the threshold.

    The mask prompt and the low-resolution logits are ``MASK_TO_EMBEDDING_RATIO`` times the side of the main image
    embedding (256 for SAM and SAM 2, 288 for SAM 3). Prompts reach the decoder parts as ``PromptArrays``, laid out
    as the model's prompt encoder reads them (``IS_BOX_PADDED``). Subclasses load the part modules of their model
    (``load_modules``) and provide the processor steps ``_preprocess`` and ``_upscale``; the main embedding must be
    the last image feature.

    Appearances follow PerSAM: an appearance is the main embedding of the reference image averaged under the
    reference mask, weighted by the fraction of each embedding cell the mask covers; ``locate`` places the positive
    and negative points at the pixel centers of the highest and lowest cosine similarity upscaled to the image like
    mask logits. Prompts with appearances bias the decoder's token-to-image attention by the standardized
    similarity and add the appearance to the prompt tokens (``AppearanceGuidance``).

    Attributes
    ----------
    settings : PromptableSegmenterSettings
        Backend, batching, device and precision.
    weights_name : str
        Name of the weights; for an export, of those it was made from.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    processor : ProcessorT
        Processor resizing images and masks for the model, saved next to an export.
    parts : MaskDecoderParts[ModelRuntime]
        Image encoder and mask decoders to run.

    Raises
    ------
    ValueError
        If the settings are for another backend.
    """

    MASK_THRESHOLD: ClassVar[float] = 0.0
    STABILITY_OFFSET: ClassVar[float] = 1.0
    UPSCALE_CHUNK_SIZE: ClassVar[int] = 8
    MASK_TO_EMBEDDING_RATIO: ClassVar[int] = 4
    IS_BOX_PADDED: ClassVar[bool]

    processor: ProcessorT
    parts: MaskDecoderParts[ModelRuntime]

    @classmethod
    @override
    def from_checkpoint(cls, settings: PromptableSegmenterSettings, checkpoint: Checkpoint) -> Self:
        """
        Load the parts and the processor of a checkpoint and run them with PyTorch.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            Backend, batching, device and precision.
        checkpoint : Checkpoint
            Checkpoint of ``settings.weights``.

        Returns
        -------
        Self
            Loaded segmenter.

        Raises
        ------
        ValueError
            If the settings are for another backend or the checkpoint is not one of the backend's model types.
        """
        return cls(
            settings=settings,
            weights_name=checkpoint.name,
            license=checkpoint.license,
            parts=cls.load_modules(checkpoint).to_runtime(
                TorchDevicePlacement(settings.execution.device, settings.execution.precision)
            ),
            processor=cls.load_processor(checkpoint),
        )

    @staticmethod
    def class_of(backend: PromptableBackend) -> type["MaskDecoderSegmenter[ProcessorMixin]"]:
        """
        Segmenter class of a SAM-family backend, the families whose parts are exported.

        Parameters
        ----------
        backend : PromptableBackend
            Model family.

        Returns
        -------
        type[MaskDecoderSegmenter[ProcessorMixin]]
            Class whose ``BACKEND`` is the family.

        Raises
        ------
        ValueError
            If the segmenter of the backend is not split into parts.
        """
        segmenter_class: type[PromptableSegmenter] = backend.segmenter_class
        if issubclass(segmenter_class, MaskDecoderSegmenter):
            return cast(type["MaskDecoderSegmenter[ProcessorMixin]"], segmenter_class)
        raise ValueError(f"{backend} segmenters are not exported and run with {RuntimeKind.PYTORCH} only.")

    @classmethod
    @abstractmethod
    def load_processor(cls, checkpoint: Checkpoint) -> ProcessorT:
        """
        Load the processor of a checkpoint of this backend, or of an export directory.

        Parameters
        ----------
        checkpoint : Checkpoint
            Checkpoint or export directory.

        Returns
        -------
        ProcessorT
            Processor resizing images and masks for the model.
        """

    @classmethod
    @abstractmethod
    def load_modules(cls, checkpoint: Checkpoint) -> MaskDecoderParts[SegmenterModule]:
        """
        Load the PyTorch modules of the parts of a checkpoint of this backend.

        Parameters
        ----------
        checkpoint : Checkpoint
            Checkpoint to load.

        Returns
        -------
        MaskDecoderParts[SegmenterModule]
            Modules in float32 on the CPU.

        Raises
        ------
        ValueError
            If the checkpoint is not one of the backend's model types.
        """

    @abstractmethod
    def _preprocess(self, images: Sequence[Image.Image]) -> tuple[torch.Tensor, list[ModelInputPlacement]]:
        """
        Resize and normalize RGB images for the image encoder.

        Parameters
        ----------
        images : Sequence[Image.Image]
            RGB images.

        Returns
        -------
        tuple[torch.Tensor, list[ModelInputPlacement]]
            Pixel values on the CPU, shape (B, C, S, S), and the placement of each image inside the model input.
        """

    @abstractmethod
    def _upscale(self, low_resolution_logits: torch.Tensor, placement: ModelInputPlacement) -> torch.Tensor:
        """
        Resize low-resolution logits to the source image without binarizing them.

        Parameters
        ----------
        low_resolution_logits : torch.Tensor
            Logits as float32 on the CPU, shape (M, h, w).
        placement : ModelInputPlacement
            Placement of the image inside the model input.

        Returns
        -------
        torch.Tensor
            Logits over the source image as float32 on the CPU, shape (M, H, W).
        """

    def _encode_mini_batch(self, images: Sequence[Image.Image]) -> list[EncodedImage]:
        pixel_values, placements = self._preprocess(images)
        encoder: ModelRuntime = self.parts.image_encoder
        outputs: dict[str, torch.Tensor] = encoder.run_tensors(
            encoder.select_inputs({"pixel_values": pixel_values.float()})
        )
        features: list[torch.Tensor] = [outputs[name] for name in encoder.output_names]
        return [
            EncodedImage(
                features=tuple(feature[index : index + 1] for feature in features),
                placement=placement,
                backend=self.BACKEND,
                weights_name=self.weights_name,
            )
            for index, placement in enumerate(placements)
        ]

    def decoder_inputs(self, encoding: EncodedImage, prompts: Sequence[ObjectPrompt]) -> dict[str, torch.Tensor]:
        """
        Build the inputs of one decoder pass, as the decoder parts read them.

        Parameters
        ----------
        encoding : EncodedImage
            Image the prompts refer to, encoded by this segmenter.
        prompts : Sequence[ObjectPrompt]
            Prompts with the same elements and point count, validated for the image.

        Returns
        -------
        dict[str, torch.Tensor]
            Image features by image encoder output name, where the image encoder left them, and ``PromptArrays``
            inputs on the CPU.

        Raises
        ------
        ValueError
            If the prompts cannot be decoded together (``PromptArrays.build``).
        """
        arrays: PromptArrays = PromptArrays.build(
            prompts, encoding.placement, self._mask_input_size_of(encoding), encoding.features[-1], self.IS_BOX_PADDED
        )
        features: dict[str, torch.Tensor] = dict(
            zip(self.parts.image_encoder.output_names, encoding.features, strict=True)
        )
        return features | {name: torch.from_numpy(values) for name, values in arrays.inputs.items()}

    def _decode(self, inputs: dict[str, torch.Tensor], is_multimask: bool) -> DecodedMasks:
        decoder: ModelRuntime = self.parts.multi_mask_decoder if is_multimask else self.parts.single_mask_decoder
        outputs: dict[str, torch.Tensor] = decoder.run_tensors(decoder.select_inputs(inputs))
        return DecodedMasks(
            low_resolution_logits=outputs["masks"][0].float().cpu(),
            iou_scores=outputs["iou_scores"][0].float().cpu(),
        )

    def _segment_encoded(
        self, encoding: EncodedImage, prompts: Sequence[ObjectPrompt], mask_output: MaskOutput
    ) -> ObjectSegmentationResult:
        if not prompts:
            return ObjectSegmentationResult.empty(prompts, encoding.image_size)
        # Prompts of one key have the same number of tokens, so they are decoded together without padding.
        groups: dict[tuple[frozenset[PromptElement], int], list[int]] = {}
        for prompt_index, prompt in enumerate(prompts):
            groups.setdefault((prompt.elements, prompt.point_count), []).append(prompt_index)
        logits: list[torch.Tensor] = []
        scores: list[torch.Tensor] = []
        prompt_indices: list[int] = []
        for (elements, _), group_indices in groups.items():
            is_multimask: bool = mask_output.is_multimask(prompts[group_indices[0]].is_ambiguous)
            pass_size: int = 1 if PromptElement.MASK in elements else self.settings.decode_batch_size
            for start in range(0, len(group_indices), pass_size):
                pass_indices: list[int] = group_indices[start : start + pass_size]
                decoded: DecodedMasks = self._decode(
                    self.decoder_inputs(encoding, [prompts[index] for index in pass_indices]), is_multimask
                )
                if is_multimask and not mask_output.is_every_candidate_kept:
                    decoded = decoded.best()
                logits.append(decoded.low_resolution_logits.flatten(0, 1))
                scores.append(decoded.iou_scores.flatten())
                prompt_indices.extend(index for index in pass_indices for _ in range(decoded.masks_per_prompt))
        order: Int64Array = np.argsort(prompt_indices, kind="stable").astype(np.int64)
        return self._result_of(
            torch.cat(logits)[order], torch.cat(scores)[order], np.array(prompt_indices)[order], prompts, encoding
        )

    def _result_of(
        self,
        logits: torch.Tensor,
        scores: torch.Tensor,
        prompt_indices: Int64Array,
        prompts: Sequence[ObjectPrompt],
        encoding: EncodedImage,
    ) -> ObjectSegmentationResult:
        image_size: ImageSize = encoding.image_size
        # Filled in place: concatenating chunks would hold every full-size mask twice.
        masks: BoolArray = np.empty((len(logits), image_size.height, image_size.width), dtype=np.bool_)
        stability_scores: Float64Array = np.empty(len(logits), dtype=np.float64)
        for start in range(0, len(logits), self.UPSCALE_CHUNK_SIZE):
            chunk: slice = slice(start, start + self.UPSCALE_CHUNK_SIZE)
            upscaled: torch.Tensor = self._upscale(logits[chunk], encoding.placement)
            masks[chunk] = (upscaled > self.MASK_THRESHOLD).numpy()
            stability_scores[chunk] = self._stability_scores(upscaled)
        return ObjectSegmentationResult(
            masks=masks,
            scores=scores.clamp(0.0, 1.0).numpy().astype(np.float64),
            stability_scores=stability_scores,
            prompt_indices=prompt_indices,
            prompts=tuple(prompts),
            mask_logits=tuple(
                MaskLogits(
                    logits=mask_logits,
                    backend=self.BACKEND,
                    weights_name=self.weights_name,
                    image_size=image_size,
                )
                for mask_logits in logits.numpy()
            ),
            image_size=image_size,
        )

    def _learn_appearance(self, encoding: EncodedImage, mask: BoolArray) -> ObjectAppearance:
        image_embedding: torch.Tensor = encoding.features[-1][0].float().cpu()
        coverage: Float32Array = encoding.placement.to_mask_coverage(mask, int(image_embedding.shape[-1]))
        weights: torch.Tensor = torch.from_numpy(coverage).flatten()
        embedding: torch.Tensor = image_embedding.flatten(1) @ weights / weights.sum()
        return ObjectAppearance(
            embedding=embedding.numpy().astype(np.float32),
            backend=self.BACKEND,
            weights_name=self.weights_name,
        )

    def _locate(self, encoding: EncodedImage, appearances: Sequence[ObjectAppearance]) -> list[ObjectPrompt]:
        guidance: AppearanceGuidance = AppearanceGuidance.build(appearances, encoding.features[-1])
        mask_input_size: int = self._mask_input_size_of(encoding)
        width: int = encoding.image_size.width
        prompts: list[ObjectPrompt] = []
        for start in range(0, len(appearances), self.UPSCALE_CHUNK_SIZE):
            similarity: torch.Tensor = functional.interpolate(
                guidance.similarity[start : start + self.UPSCALE_CHUNK_SIZE, None].cpu(),
                size=(mask_input_size, mask_input_size),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            upscaled: torch.Tensor = self._upscale(similarity, encoding.placement).flatten(1)
            highest_indices: Int64Array = upscaled.argmax(dim=1).numpy()
            lowest_indices: Int64Array = upscaled.argmin(dim=1).numpy()
            for offset in range(len(highest_indices)):
                prompts.append(
                    ObjectPrompt(
                        positive_points=self._pixel_center_of(int(highest_indices[offset]), width),
                        negative_points=self._pixel_center_of(int(lowest_indices[offset]), width),
                        appearance=appearances[start + offset],
                    )
                )
        return prompts

    @staticmethod
    def _pixel_center_of(flat_index: int, width: int) -> Points2D:
        row, column = divmod(flat_index, width)
        return Points2D(value=np.array([[column + 0.5, row + 0.5]], dtype=np.float64))

    def _mask_input_size_of(self, encoding: EncodedImage) -> int:
        return self.MASK_TO_EMBEDDING_RATIO * int(encoding.features[-1].shape[-1])

    def _stability_scores(self, logits: torch.Tensor) -> Float64Array:
        intersections: torch.Tensor = (logits > self.MASK_THRESHOLD + self.STABILITY_OFFSET).sum(dim=(1, 2))
        unions: torch.Tensor = (logits > self.MASK_THRESHOLD - self.STABILITY_OFFSET).sum(dim=(1, 2))
        scores: torch.Tensor = torch.where(
            unions > 0, intersections.double() / unions.clamp(min=1).double(), torch.zeros_like(unions.double())
        )
        return scores.numpy().astype(np.float64)
