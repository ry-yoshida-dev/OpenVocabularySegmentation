from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Self

import numpy as np
import torch
from array_type import BoolArray, Float32Array, Float64Array, Int64Array
from image_container import ImageInput
from image_tools import ImageSize
from inference_engine import HostUploader, ModelRuntime, TorchDevicePlacement
from open_vocabulary_detector import Prompt, PromptKind
from PIL import Image
from transformers import Sam3LiteTextModel, Sam3Model, Sam3Processor
from transformers.models.sam3.modeling_sam3 import Sam3ImageSegmentationOutput

from .....backends import SegmenterBackend
from .....loading.checkpoint import Checkpoint
from .....postprocessing import MaskBinarizer
from .....prompt import BoxExemplars, ImageExemplars
from .....results import SegmentationResult, SemanticSegmentationResult
from .....settings import SegmenterSettings
from ....segmenter import OpenVocabularySegmenter
from ...parts import SegmenterModule
from .model_outputs import Sam3ConceptModel
from .multiplex_checkpoint import MultiplexCheckpoint
from .parts import Sam3ConceptParts, Sam3DetectorModule
from .prediction_accumulator import Sam3PredictionAccumulator
from .prompt_encoder import PromptEncoder
from .prompt_encoding import PromptEncoding
from .prompt_tokens import PromptTokens


@dataclass(eq=False)
class Sam3Segmenter(OpenVocabularySegmenter):
    """
    SAM 3 promptable concept segmentation backed by ``transformers.Sam3Model`` (or ``Sam3LiteTextModel``),
    which SAM 3.1 checkpoints are loaded into too (``MultiplexCheckpoint``).

    SAM 3 finds and masks every instance of a concept on its own. A concept is a text query or a visual query, whose
    reference boxes are encoded on their reference images (``PromptEncoder``), optionally with box exemplars drawn on
    the image (``ImageExemplars``): positive boxes show the class, negative boxes show look-alikes to exclude, and a
    class may also be defined by its boxes alone (``BoxExemplars.is_text_ignored``), which SAM 3 reads as the text
    ``PromptEncoder.VISUAL_TEXT``. Besides instances, the semantic head gives a probability map per class
    (``segment_semantic_images``).

    The model runs as the four parts of ``Sam3ConceptParts`` (vision, text, geometry, detector), by PyTorch or, from
    an export, by ONNX Runtime or a Triton server. The images of a mini-batch are encoded once, the queries of a
    prompt are encoded once and reused while the same prompt is segmented, and the detector runs once per query
    over the images without exemplars of its class and once over the images with exemplars. The exemplars of each
    image are encoded on it, and the prompt rows of the images are padded to the longest with masked-out tokens.
    An instance scores the product of its query match and the presence of the concept in the image. Queries run
    independently, so one object may be found by several queries; the class-wise NMS merges those of one class.

    Masks are upscaled as probabilities, like the ``transformers`` post-processing does, but a few at a time
    (``MaskBinarizer``), since all masks of a large image together would take gigabytes.

    Attributes
    ----------
    settings : SegmenterSettings
        Batching and thresholds; device and precision are those of ``parts``.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    processor : Sam3Processor
        Processor of the checkpoint of the parts.
    parts : Sam3ConceptParts[ModelRuntime]
        Parts to run.

    Raises
    ------
    ValueError
        If the settings are for another backend.
    """

    BACKENDS: ClassVar[frozenset[SegmenterBackend]] = frozenset({SegmenterBackend.SAM3})
    MODEL_TYPES: ClassVar[frozenset[str]] = frozenset({"sam3", "sam3_video", "sam3_lite_text"})
    LITE_TEXT_MODEL_TYPE: ClassVar[str] = "sam3_lite_text"
    MASK_THRESHOLD: ClassVar[float] = 0.5

    processor: Sam3Processor
    parts: Sam3ConceptParts[ModelRuntime]
    _prompt_encoder: PromptEncoder = field(init=False, repr=False)
    _visual_only_encoder: PromptEncoder = field(init=False, repr=False)
    _active_encoding: PromptEncoding | None = field(default=None, init=False, repr=False)
    _visual_only_encoding: PromptEncoding | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self._prompt_encoder = PromptEncoder(self.parts, self.processor)
        self._visual_only_encoder = PromptEncoder(self.parts, self.processor)

    @classmethod
    def from_checkpoint(cls, settings: SegmenterSettings, checkpoint: Checkpoint) -> Self:
        """
        Load SAM 3 and run it with PyTorch.

        Parameters
        ----------
        settings : SegmenterSettings
            Batching, device, precision and thresholds.
        checkpoint : Checkpoint
            SAM 3 checkpoint of ``settings.weights``.

        Returns
        -------
        Self
            Loaded segmenter.

        Raises
        ------
        ValueError
            If the settings are for another backend or the checkpoint is not one of ``MODEL_TYPES``.
        """
        return cls(
            settings=settings,
            license=checkpoint.license,
            processor=checkpoint.load_processor(Sam3Processor),
            parts=cls.load_modules(checkpoint).to_runtime(
                TorchDevicePlacement(settings.execution.device, settings.execution.precision)
            ),
        )

    @classmethod
    def load_modules(
        cls, checkpoint: Checkpoint, attention_implementation: str | None = None
    ) -> Sam3ConceptParts[SegmenterModule]:
        """
        Load the detector of a checkpoint in float32 on the CPU and wrap its parts.

        Parameters
        ----------
        checkpoint : Checkpoint
            Checkpoint to load.
        attention_implementation : str | None, optional
            ``attn_implementation`` of ``transformers``; None keeps the default. ONNX export takes ``"eager"``,
            since the decomposition of scaled dot-product attention fails to trace the detector.

        Returns
        -------
        Sam3ConceptParts[SegmenterModule]
            Modules of the four parts.

        Raises
        ------
        ValueError
            If the checkpoint is not one of ``MODEL_TYPES``.
        """
        model_type: str = checkpoint.require_model_type(cls.MODEL_TYPES)
        if MultiplexCheckpoint.is_present_in(checkpoint):
            return Sam3ConceptParts.modules_of(MultiplexCheckpoint(checkpoint).load_detector(attention_implementation))
        model_class: type[Sam3Model | Sam3LiteTextModel] = (
            Sam3LiteTextModel if model_type == cls.LITE_TEXT_MODEL_TYPE else Sam3Model
        )
        model: Sam3ConceptModel = checkpoint.load_model(model_class, attn_implementation=attention_implementation)
        return Sam3ConceptParts.modules_of(model)

    @property
    def supported_prompt_kinds(self) -> frozenset[PromptKind]:
        """
        Query kinds the segmenter accepts.

        Returns
        -------
        frozenset[PromptKind]
            ``TEXT`` and ``VISUAL``; boxes on the segmented images refine concepts through ``ImageExemplars``.
        """
        return frozenset({PromptKind.TEXT, PromptKind.VISUAL})

    @property
    def is_exemplar_supported(self) -> bool:
        """
        Whether the segmenter reads box exemplars next to the prompt.

        Returns
        -------
        bool
            Always True.
        """
        return True

    def segment_semantic(
        self, image: ImageInput, prompt: Prompt, exemplars: ImageExemplars | None = None
    ) -> SemanticSegmentationResult:
        """
        Probability map of every class of the prompt in a single image.

        Parameters
        ----------
        image : ImageInput
            Input image, a PIL image or an ``image_container`` container of any channel order.
        prompt : Prompt
            Classes to segment.
        exemplars : ImageExemplars | None, optional
            Box exemplars drawn on ``image``.

        Returns
        -------
        SemanticSegmentationResult
            Per-class probabilities of the image.
        """
        return self.segment_semantic_images([image], prompt, None if exemplars is None else [exemplars])[0]

    def segment_semantic_images(
        self,
        images: Sequence[ImageInput],
        prompt: Prompt,
        exemplars: Sequence[ImageExemplars | None] | None = None,
    ) -> list[SemanticSegmentationResult]:
        """
        Probability map of every class of the prompt in many images, processed in mini-batches.

        Parameters
        ----------
        images : Sequence[ImageInput]
            Input images of arbitrary size.
        prompt : Prompt
            Classes to segment.
        exemplars : Sequence[ImageExemplars | None] | None, optional
            Box exemplars of each image.

        Raises
        ------
        ValueError
            If ``images`` is empty, the prompt uses an unsupported query kind, or the exemplars do not match the
            images.
        KeyError
            If exemplars refer to a class that is not in the prompt.

        Returns
        -------
        list[SemanticSegmentationResult]
            One result per image, in input order.
        """
        results: list[SemanticSegmentationResult] = []
        for rgb_images, mini_batch_exemplars in self._mini_batches(images, prompt, exemplars):
            results.extend(
                self._predict(rgb_images, prompt, mini_batch_exemplars, is_semantic_requested=True).semantics
            )
        return results

    def _segment_mini_batch(
        self, images: Sequence[Image.Image], prompt: Prompt, exemplars: Sequence[ImageExemplars | None]
    ) -> list[SegmentationResult]:
        return list(self._predict(images, prompt, exemplars, is_semantic_requested=False).instances)

    def _predict(
        self,
        images: Sequence[Image.Image],
        prompt: Prompt,
        exemplars: Sequence[ImageExemplars | None],
        is_semantic_requested: bool,
    ) -> Sam3PredictionAccumulator:
        encoding: PromptEncoding = self._encoding_of(prompt)
        image_sizes: list[ImageSize] = [ImageSize.from_image(image) for image in images]
        accumulator: Sam3PredictionAccumulator = Sam3PredictionAccumulator.start(
            prompt, image_sizes, is_semantic_requested
        )
        features: dict[str, torch.Tensor] = self._prompt_encoder.encode_images(images)
        for query_id, class_id in enumerate(prompt.query_class_ids):
            for rows in self._prompt_rows(features, image_sizes, query_id, encoding, exemplars):
                self._detect(features, rows, query_id, class_id, accumulator)
        return accumulator

    def _prompt_rows(
        self,
        features: Mapping[str, torch.Tensor],
        image_sizes: Sequence[ImageSize],
        query_id: int,
        encoding: PromptEncoding,
        exemplars: Sequence[ImageExemplars | None],
    ) -> list[dict[int, PromptTokens]]:
        """
        Prompt row of every image for one query, by image index, in the groups the detector runs on together: images
        without exemplars, with exemplars refining the query, and with exemplars replacing its text. Every row ends with
        the geometry of its image, which is the CLS token alone without exemplars.
        """
        class_ids: Sequence[int] = encoding.prompt.query_class_ids
        class_id: int = class_ids[query_id]
        text_row: PromptTokens = encoding.row(query_id)
        plain: dict[int, PromptTokens] = {}
        refined: dict[int, PromptTokens] = {}
        visual_only: dict[int, PromptTokens] = {}
        for index, image_exemplars in enumerate(exemplars):
            boxes: BoxExemplars | None = (
                None if image_exemplars is None else image_exemplars.of_class(encoding.prompt.class_names[class_id])
            )
            if boxes is None:
                plain[index] = PromptTokens.joined((text_row, self._prompt_encoder.cls_token(features, index)))
                continue
            # Every query of the class would find the same instances from the boxes alone, so only the first one runs.
            if boxes.is_text_ignored and class_ids.index(class_id) != query_id:
                continue
            geometry: PromptTokens = self._prompt_encoder.geometry(features, index, boxes, image_sizes[index])
            if boxes.is_text_ignored:
                visual_only[index] = PromptTokens.joined((self._visual_only_encoding_of().row(0), geometry))
            else:
                refined[index] = PromptTokens.joined((text_row, geometry))
        return [rows for rows in (plain, refined, visual_only) if rows]

    def _detect(
        self,
        features: Mapping[str, torch.Tensor],
        rows: Mapping[int, PromptTokens],
        query_id: int,
        class_id: int,
        accumulator: Sam3PredictionAccumulator,
    ) -> None:
        image_indices: list[int] = list(rows)
        prompt_features, prompt_mask = PromptEncoding.padded_rows(list(rows.values()))
        detector: ModelRuntime = self.parts.detector
        inputs: dict[str, torch.Tensor] = self._select_images(features, image_indices, len(accumulator.image_sizes))
        inputs.update(prompt_features=prompt_features, prompt_mask=prompt_mask)
        outputs: dict[str, torch.Tensor] = detector.run_tensors(detector.select_inputs(inputs))
        segmentation: Sam3ImageSegmentationOutput = Sam3DetectorModule.model_output(outputs)
        if accumulator.is_semantic_requested:
            self._collect_semantics(segmentation, image_indices, class_id, accumulator)
        else:
            self._collect_instances(segmentation, image_indices, query_id, accumulator)

    def _collect_instances(
        self,
        outputs: Sam3ImageSegmentationOutput,
        indices: Sequence[int],
        query_id: int,
        accumulator: Sam3PredictionAccumulator,
    ) -> None:
        if outputs.pred_logits is None or outputs.presence_logits is None:
            raise TypeError("the detector returned no query or presence logits.")
        scores: torch.Tensor = outputs.pred_logits.sigmoid() * outputs.presence_logits.sigmoid()
        for row, image_index in enumerate(indices):
            is_kept: torch.Tensor = scores[row] > self.thresholds.confidence_threshold
            confidences: Float64Array = scores[row][is_kept].float().cpu().numpy().astype(np.float64)
            masks: BoolArray = MaskBinarizer.upscaled(
                outputs.pred_masks[row][is_kept].sigmoid(), accumulator.image_sizes[image_index], self.MASK_THRESHOLD
            )
            query_ids: Int64Array = np.full(len(confidences), query_id, dtype=np.int64)
            accumulator.add_instances(image_index, masks, confidences, query_ids)

    def _collect_semantics(
        self,
        outputs: Sam3ImageSegmentationOutput,
        indices: Sequence[int],
        class_id: int,
        accumulator: Sam3PredictionAccumulator,
    ) -> None:
        image_sizes: tuple[ImageSize, ...] = accumulator.image_sizes
        target_sizes: list[tuple[int, int]] = [
            (image_sizes[index].height, image_sizes[index].width) for index in indices
        ]
        semantics: list[object] = self.processor.post_process_semantic_segmentation(
            outputs, target_sizes=target_sizes, return_segmentation_scores=True
        )
        for image_index, semantic in zip(indices, semantics, strict=True):
            scores: object = getattr(semantic, "segmentation_scores", None)
            if not isinstance(scores, torch.Tensor):
                raise TypeError(f"unexpected semantic segmentation output: {type(semantic)}")
            probabilities: Float32Array = (
                scores.float().cpu().numpy().reshape(image_sizes[image_index].height, image_sizes[image_index].width)
            )
            accumulator.add_semantic(image_index, class_id, probabilities)

    @staticmethod
    def _select_images(
        features: Mapping[str, torch.Tensor], indices: Sequence[int], image_count: int
    ) -> dict[str, torch.Tensor]:
        if list(indices) == list(range(image_count)):
            return dict(features)
        return {
            name: values.index_select(0, HostUploader.tensor(indices, torch.int64, values.device))
            for name, values in features.items()
        }

    def _encoding_of(self, prompt: Prompt) -> PromptEncoding:
        # Read once: another thread may replace the encoding kept for the next call at any moment.
        encoding: PromptEncoding | None = self._active_encoding
        if encoding is None or encoding.prompt != prompt:
            encoding = self._prompt_encoder.encode(prompt)
            self._active_encoding = encoding
        return encoding

    def _visual_only_encoding_of(self) -> PromptEncoding:
        if self._visual_only_encoding is None:
            self._visual_only_encoding = self._visual_only_encoder.encode(
                Prompt.from_class_names((PromptEncoder.VISUAL_TEXT,))
            )
        return self._visual_only_encoding
