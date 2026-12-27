from abc import abstractmethod
from collections.abc import Sequence
from typing import ClassVar, Final, TypeGuard

import numpy as np
import torch
from array_type import BoolArray, Float32Array, Float64Array, Int64Array
from geometry import Points2D
from image_size import ImageSize
from inference_engine import ModelRuntime, RuntimeKind, TorchRuntime
from model_loader.transformers import TransformersLoader
from PIL import Image
from torch.nn import functional

from ...object_prompt import MaskLogits, ObjectAppearance, ObjectPrompt
from ...options import MaskOutput
from ...promptable import EncodedImage, ModelFrame, PromptableSegmenter, PromptableSegmenterSettings
from ...result import ObjectSegmentationResult
from ..checkpoint_config import CheckpointConfig
from .appearance_guidance import AppearanceGuidance
from .decoded_masks import DecodedMasks
from .modules import MaskDecoderModules
from .prediction import PromptMask
from .preprocessed_images import PreprocessedImages
from .pretrained_processor import PretrainedProcessor
from .prompt_arrays import PromptArrays
from .prompt_signature import PromptSignature
from .towers import MaskDecoderTowers


class MaskDecoderSegmenter[ProcessorT: PretrainedProcessor](PromptableSegmenter):
    """
    Base of SAM-family segmenters: an image encoder graph run once per image and a light prompt encoder and mask
    decoder graph run per prompt pass, by PyTorch, ONNX Runtime or a Triton server (``MaskDecoderTowers``).

    Prompts of one image are grouped by ``PromptSignature`` and every group is decoded in passes of at most
    ``settings.decode_batch_size`` prompts without padding, so batching never changes a mask; prompts with a mask
    are decoded one at a time. ``MaskOutput`` selects the single-mask or three-mask head per group. Mask logits are
    upscaled to the image ``UPSCALE_CHUNK_SIZE`` masks at a time, binarized at ``MASK_THRESHOLD`` and scored for
    stability, the IoU of the masks binarized ``STABILITY_OFFSET`` above and below the threshold.

    The mask prompt and the low-resolution logits are ``MASK_TO_EMBEDDING_RATIO`` times the side of the main image
    embedding (256 for SAM and SAM 2, 288 for SAM 3). Prompts reach the decoder graphs as ``PromptArrays``, laid out
    as the model's prompt encoder reads them (``IS_BOX_PADDED``). Subclasses load the graph modules of their model
    (``load_modules``) and provide the processor steps ``_preprocess`` and ``_upscale``; the main embedding must be
    the last image feature.

    Appearances follow PerSAM: an appearance is the main embedding of the reference image averaged under the
    reference mask, weighted by the fraction of each embedding cell the mask covers; ``locate`` places the positive
    and negative points at the pixel centers of the highest and lowest cosine similarity upscaled to the image like
    mask logits. Prompts with appearances bias the decoder's token-to-image attention by the standardized
    similarity and add the appearance to the prompt tokens (``AppearanceGuidance``).
    """

    MASK_THRESHOLD: ClassVar[float] = 0.0
    STABILITY_OFFSET: ClassVar[float] = 1.0
    UPSCALE_CHUNK_SIZE: ClassVar[int] = 8
    MASK_TO_EMBEDDING_RATIO: ClassVar[int] = 4
    IS_BOX_PADDED: ClassVar[bool]

    def __init__(
        self,
        settings: PromptableSegmenterSettings,
        towers: MaskDecoderTowers | None = None,
        source_weights_path: str | None = None,
    ) -> None:
        """
        Check the checkpoint, load it with PyTorch or take towers run by another runtime, then load the processor.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            Checkpoint, batching, device and precision; with a runtime other than ``PYTORCH``, ``weights_path`` is an
            export directory, whose checkpoint is not checked.
        towers : MaskDecoderTowers | None
            Graphs to run; None loads the checkpoint of ``settings`` and runs it with PyTorch on its device and
            precision.
        source_weights_path : str | None
            Checkpoint the towers come from; None takes ``settings.weights_path``.

        Raises
        ------
        ValueError
            If the checkpoint is not one of the backend's model types.
        """
        super().__init__(settings, source_weights_path)
        loader: TransformersLoader = settings.checkpoint_loader()
        if settings.execution.runtime is RuntimeKind.PYTORCH:
            CheckpointConfig.require_model_type(loader, self.BACKEND.model_types)
        self._towers: MaskDecoderTowers = (
            self.load_modules(loader).to_towers(TorchRuntime(settings.execution.device, settings.execution.precision))
            if towers is None
            else towers
        )
        self._processor: Final[ProcessorT] = self.load_processor(loader)

    @staticmethod
    def is_class_of(
        segmenter_class: type[PromptableSegmenter],
    ) -> TypeGuard[type["MaskDecoderSegmenter[PretrainedProcessor]"]]:
        """
        Whether a promptable segmenter class is a SAM-family segmenter running graphs.

        Parameters
        ----------
        segmenter_class : type[PromptableSegmenter]
            Class of a backend.

        Returns
        -------
        bool
            True for subclasses of ``MaskDecoderSegmenter``.
        """
        return issubclass(segmenter_class, MaskDecoderSegmenter)

    @classmethod
    @abstractmethod
    def load_processor(cls, loader: TransformersLoader) -> ProcessorT:
        """
        Load the processor of a checkpoint of this backend, or of an export directory.

        Parameters
        ----------
        loader : TransformersLoader
            Loader of the checkpoint or of the export directory.

        Returns
        -------
        ProcessorT
            Processor resizing images and masks for the model.
        """

    @classmethod
    @abstractmethod
    def load_modules(cls, loader: TransformersLoader) -> MaskDecoderModules:
        """
        Load the PyTorch modules of the graphs of a checkpoint of this backend.

        Parameters
        ----------
        loader : TransformersLoader
            Loader of the checkpoint.

        Returns
        -------
        MaskDecoderModules
            Modules in float32 on the CPU.
        """

    @abstractmethod
    def _preprocess(self, images: Sequence[Image.Image]) -> PreprocessedImages:
        """
        Resize and normalize RGB images for the image encoder.

        Parameters
        ----------
        images : Sequence[Image.Image]
            RGB images.

        Returns
        -------
        PreprocessedImages
            Pixel values and frames.
        """

    @abstractmethod
    def _upscale(self, low_resolution_logits: torch.Tensor, frame: ModelFrame) -> torch.Tensor:
        """
        Resize low-resolution logits to the source image without binarizing them.

        Parameters
        ----------
        low_resolution_logits : torch.Tensor
            Logits as float32 on the CPU, shape (M, h, w).
        frame : ModelFrame
            Placement of the image inside the model input.

        Returns
        -------
        torch.Tensor
            Logits over the source image as float32 on the CPU, shape (M, H, W).
        """

    def _encode_mini_batch(self, images: Sequence[Image.Image]) -> list[EncodedImage]:
        preprocessed: PreprocessedImages = self._preprocess(images)
        encoder: ModelRuntime = self._towers.image_encoder
        outputs: dict[str, torch.Tensor] = encoder.run_tensors(
            encoder.select_inputs({"pixel_values": preprocessed.pixel_values.float()})
        )
        features: list[torch.Tensor] = [outputs[name] for name in encoder.output_names]
        return [
            EncodedImage(
                features=tuple(feature[index : index + 1] for feature in features),
                frame=frame,
                backend=self.BACKEND,
                weights_path=self.source_weights_path,
            )
            for index, frame in enumerate(preprocessed.frames)
        ]

    def decoder_inputs(self, encoding: EncodedImage, prompts: Sequence[ObjectPrompt]) -> dict[str, torch.Tensor]:
        """
        Build the inputs of one decoder pass, as the decoder graphs read them.

        Parameters
        ----------
        encoding : EncodedImage
            Image the prompts refer to, encoded by this segmenter.
        prompts : Sequence[ObjectPrompt]
            Prompts sharing one ``PromptSignature``, validated for the image.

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
            prompts, encoding.frame, self._mask_input_size_of(encoding), encoding.features[-1], self.IS_BOX_PADDED
        )
        features: dict[str, torch.Tensor] = dict(
            zip(self._towers.image_encoder.output_names, encoding.features, strict=True)
        )
        return features | {name: torch.from_numpy(values) for name, values in arrays.inputs.items()}

    def _decode(self, inputs: dict[str, torch.Tensor], is_multimask: bool) -> DecodedMasks:
        decoder: ModelRuntime = self._towers.mask_decoder(is_multimask)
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
        groups: dict[PromptSignature, list[int]] = {}
        for prompt_index, prompt in enumerate(prompts):
            groups.setdefault(PromptSignature.of(prompt), []).append(prompt_index)
        prompt_masks: list[PromptMask] = []
        for signature, prompt_indices in groups.items():
            is_multimask: bool = mask_output.is_multimask(signature.is_ambiguous)
            pass_size: int = self.settings.decode_batch_size if signature.is_batchable else 1
            for start in range(0, len(prompt_indices), pass_size):
                pass_indices: list[int] = prompt_indices[start : start + pass_size]
                decoded: DecodedMasks = self._decode(
                    self.decoder_inputs(encoding, [prompts[index] for index in pass_indices]), is_multimask
                )
                if is_multimask and not mask_output.is_every_candidate_kept:
                    decoded = decoded.best()
                prompt_masks.extend(self._prompt_masks_of(decoded, pass_indices, encoding))
        prompt_masks.sort(key=lambda prompt_mask: (prompt_mask.prompt_index, prompt_mask.candidate_index))
        image_size: ImageSize = encoding.image_size
        return ObjectSegmentationResult(
            masks=np.stack([prompt_mask.mask for prompt_mask in prompt_masks]).reshape(
                -1, image_size.height, image_size.width
            ),
            scores=np.array([prompt_mask.score for prompt_mask in prompt_masks], dtype=np.float64),
            stability_scores=np.array([prompt_mask.stability_score for prompt_mask in prompt_masks], dtype=np.float64),
            prompt_indices=np.array([prompt_mask.prompt_index for prompt_mask in prompt_masks], dtype=np.int64),
            prompts=tuple(prompts),
            mask_logits=tuple(prompt_mask.mask_logits for prompt_mask in prompt_masks),
            image_size=image_size,
        )

    def _learn_appearance(self, encoding: EncodedImage, mask: BoolArray) -> ObjectAppearance:
        image_embedding: torch.Tensor = encoding.features[-1][0].float().cpu()
        coverage: Float32Array = encoding.frame.to_mask_coverage(mask, int(image_embedding.shape[-1]))
        weights: torch.Tensor = torch.from_numpy(coverage).flatten()
        embedding: torch.Tensor = image_embedding.flatten(1) @ weights / weights.sum()
        return ObjectAppearance(
            embedding=embedding.numpy().astype(np.float32),
            backend=self.BACKEND,
            weights_path=self.source_weights_path,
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
            upscaled: torch.Tensor = self._upscale(similarity, encoding.frame).flatten(1)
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

    def _prompt_masks_of(
        self, decoded: DecodedMasks, prompt_indices: Sequence[int], encoding: EncodedImage
    ) -> list[PromptMask]:
        masks_per_prompt: int = decoded.masks_per_prompt
        flat_logits: torch.Tensor = decoded.low_resolution_logits.flatten(0, 1)
        flat_scores: Float64Array = decoded.iou_scores.flatten().clamp(0.0, 1.0).numpy().astype(np.float64)
        prompt_masks: list[PromptMask] = []
        for start in range(0, flat_logits.shape[0], self.UPSCALE_CHUNK_SIZE):
            chunk_logits: torch.Tensor = flat_logits[start : start + self.UPSCALE_CHUNK_SIZE]
            upscaled: torch.Tensor = self._upscale(chunk_logits, encoding.frame)
            masks: BoolArray = (upscaled > self.MASK_THRESHOLD).numpy()
            stability_scores: Float64Array = self._stability_scores(upscaled)
            for offset in range(chunk_logits.shape[0]):
                flat_index: int = start + offset
                prompt_masks.append(
                    PromptMask(
                        prompt_index=prompt_indices[flat_index // masks_per_prompt],
                        candidate_index=flat_index % masks_per_prompt,
                        mask=masks[offset],
                        score=float(flat_scores[flat_index]),
                        stability_score=float(stability_scores[offset]),
                        mask_logits=MaskLogits(
                            logits=chunk_logits[offset].numpy(),
                            backend=self.BACKEND,
                            weights_path=self.source_weights_path,
                            image_size=encoding.image_size,
                        ),
                    )
                )
        return prompt_masks

    def _mask_input_size_of(self, encoding: EncodedImage) -> int:
        return self.MASK_TO_EMBEDDING_RATIO * int(encoding.features[-1].shape[-1])

    def _stability_scores(self, logits: torch.Tensor) -> Float64Array:
        intersections: torch.Tensor = (logits > self.MASK_THRESHOLD + self.STABILITY_OFFSET).sum(dim=(1, 2))
        unions: torch.Tensor = (logits > self.MASK_THRESHOLD - self.STABILITY_OFFSET).sum(dim=(1, 2))
        scores: torch.Tensor = torch.where(
            unions > 0, intersections.double() / unions.clamp(min=1).double(), torch.zeros_like(unions.double())
        )
        return scores.numpy().astype(np.float64)
