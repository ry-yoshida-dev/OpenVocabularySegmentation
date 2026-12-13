from collections.abc import Mapping, Sequence
from typing import ClassVar, cast

import numpy as np
import torch
from inference_engine import GraphRuntime, TorchRuntime
from open_vocabulary_detector import ImageSize, Prompt, PromptKind
from PIL import Image
from transformers import Sam3LiteTextModel, Sam3Model, Sam3Processor
from transformers.models.sam3.modeling_sam3 import Sam3ImageSegmentationOutput

from ...array_types import BoolArray, Float32Array, FloatArray, IntArray
from ...exemplars import BoxExemplars, ImageExemplars
from ...image import ImageInput, RgbImage
from ...options import SegmenterBackend
from ...result import SegmentationResult, SemanticSegmentationResult
from ...segmenter import OpenVocabularySegmenter
from ...settings import SegmenterSettings
from ..checkpoint_config import CheckpointConfig
from .graphs import Sam3ConceptModules, Sam3ConceptTowers
from .model_outputs import Sam3ConceptModel
from .prediction import Sam3Prediction
from .prompt_encoder import PromptEncoder
from .prompt_encoding import PromptEncoding
from .query_group import QueryGroup
from .reference_geometry import ReferenceGeometry


class Sam3Segmenter(OpenVocabularySegmenter):
    """
    SAM 3 promptable concept segmentation backed by ``transformers.Sam3Model`` (or ``Sam3LiteTextModel``).

    SAM 3 finds and masks every instance of a concept on its own. A concept is a text query or a visual query, whose
    reference boxes are encoded on their reference images (``PromptEncoder``), optionally with box exemplars drawn on
    the image (``ImageExemplars``): positive boxes show the class, negative boxes show look-alikes to exclude, and a
    class may also be defined by its boxes alone (``BoxExemplars.is_text_ignored``), which SAM 3 reads as the text
    ``PromptEncoder.VISUAL_TEXT``. Besides instances, the semantic head gives a probability map per class
    (``segment_semantic_images``).

    The model runs as the four graphs of ``Sam3ConceptTowers`` (vision, text, geometry, detector), by PyTorch or, from
    an export, by ONNX Runtime or a Triton server. The images of a mini-batch are encoded once, the queries of a
    prompt are encoded once and reused while the same prompt is segmented, and the detector runs once per query
    over the images without exemplars of its class and once over the images with exemplars. The exemplars of each
    image are encoded on it, and the prompt rows of the images are padded to the longest with masked-out tokens.
    An instance scores the product of its query match and the presence of the concept in the image. Queries run
    independently, so one object may be found by several queries; the class-wise NMS merges those of one class.

    When no instance of a query passes the threshold, the ``transformers``
    post-processing returns its masks at model resolution, so empty results are rebuilt at the image size.
    """

    BACKENDS: ClassVar[frozenset[SegmenterBackend]] = frozenset({SegmenterBackend.SAM3})
    MODEL_TYPES: ClassVar[frozenset[str]] = frozenset({"sam3", "sam3_video", "sam3_lite_text"})
    LITE_TEXT_MODEL_TYPES: ClassVar[frozenset[str]] = frozenset({"sam3_lite_text"})
    MASK_THRESHOLD: ClassVar[float] = 0.5

    def __init__(self, settings: SegmenterSettings, towers: Sam3ConceptTowers | None = None) -> None:
        """
        Load the processor, and the graphs unless given.

        Parameters
        ----------
        settings : SegmenterSettings
            SAM 3 checkpoint, batching, device, precision and thresholds.
        towers : Sam3ConceptTowers | None, optional
            Graphs to run; None loads the checkpoint and runs it with PyTorch on ``device`` in ``precision``.

        Raises
        ------
        ValueError
            If the graphs are loaded and the checkpoint is not one of ``MODEL_TYPES``.
        """
        super().__init__(settings)
        self._processor: Sam3Processor = Sam3Processor.from_pretrained(settings.weights_path)
        self._towers: Sam3ConceptTowers = (
            self.load_modules(settings.weights_path).to_towers(TorchRuntime(settings.device, settings.precision))
            if towers is None
            else towers
        )
        self._prompt_encoder: PromptEncoder = PromptEncoder(self._towers, self._processor)
        self._visual_only_encoder: PromptEncoder = PromptEncoder(self._towers, self._processor)
        self._active_encoding: PromptEncoding | None = None
        self._visual_only_encoding: PromptEncoding | None = None

    @classmethod
    def load_modules(cls, weights_path: str, attention_implementation: str | None = None) -> Sam3ConceptModules:
        """
        Load the detector of a checkpoint in float32 on the CPU and wrap its graphs.

        Parameters
        ----------
        weights_path : str
            Hugging Face Hub model id or local checkpoint directory.
        attention_implementation : str | None, optional
            ``attn_implementation`` of ``transformers``; None keeps the default. ONNX export takes ``"eager"``,
            since the decomposition of scaled dot-product attention fails to trace the detector.

        Returns
        -------
        Sam3ConceptModules
            Modules of the four graphs.

        Raises
        ------
        ValueError
            If the checkpoint is not one of ``MODEL_TYPES``.
        """
        model_type: str = CheckpointConfig.require_model_type(weights_path, cls.MODEL_TYPES)
        model_class: type[Sam3Model | Sam3LiteTextModel] = (
            Sam3LiteTextModel if model_type in cls.LITE_TEXT_MODEL_TYPES else Sam3Model
        )
        model: Sam3ConceptModel = model_class.from_pretrained(
            weights_path, attn_implementation=attention_implementation
        )
        return Sam3ConceptModules.of(model)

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
        if not images:
            raise ValueError("images must contain at least one image.")
        self._validate_prompt(prompt)
        image_exemplars: list[ImageExemplars | None] = self._exemplars_per_image(images, exemplars)
        results: list[SemanticSegmentationResult] = []
        for start in range(0, len(images), self.batch_size):
            rgb_images: list[Image.Image] = [
                RgbImage.from_input(image) for image in images[start : start + self.batch_size]
            ]
            mini_batch_exemplars: list[ImageExemplars | None] = image_exemplars[start : start + self.batch_size]
            for rgb_image, exemplars_of_image in zip(rgb_images, mini_batch_exemplars, strict=True):
                if exemplars_of_image is not None:
                    exemplars_of_image.validate_for(prompt, ImageSize.from_image(rgb_image))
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
    ) -> Sam3Prediction:
        encoding: PromptEncoding = self._encoding_of(prompt)
        image_sizes: list[ImageSize] = [ImageSize.from_image(image) for image in images]
        prediction: Sam3Prediction = Sam3Prediction.start(prompt, image_sizes, is_semantic_requested)
        features: dict[str, torch.Tensor] = self._prompt_encoder.encode_images(images)
        for query_id, class_id in enumerate(prompt.query_class_ids):
            for group in self._query_groups(prompt, query_id, encoding, exemplars):
                self._run_group(features, group, query_id, class_id, prediction)
        return prediction

    def _query_groups(
        self,
        prompt: Prompt,
        query_id: int,
        encoding: PromptEncoding,
        exemplars: Sequence[ImageExemplars | None],
    ) -> list[QueryGroup]:
        class_id: int = prompt.query_class_ids[query_id]
        class_name: str = prompt.class_names[class_id]
        is_first_query_of_class: bool = prompt.query_class_ids.index(class_id) == query_id
        class_exemplars: list[BoxExemplars | None] = [
            None if image_exemplars is None else image_exemplars.of_class(class_name) for image_exemplars in exemplars
        ]
        plain_indices: tuple[int, ...] = tuple(index for index, entry in enumerate(class_exemplars) if entry is None)
        text_entries: list[tuple[int, BoxExemplars]] = [
            (index, entry)
            for index, entry in enumerate(class_exemplars)
            if entry is not None and not entry.is_text_ignored
        ]
        visual_entries: list[tuple[int, BoxExemplars]] = [
            (index, entry)
            for index, entry in enumerate(class_exemplars)
            if entry is not None and entry.is_text_ignored and is_first_query_of_class
        ]
        groups: list[QueryGroup] = []
        if plain_indices:
            groups.append(
                QueryGroup(image_indices=plain_indices, text_encoding=encoding, text_index=query_id, exemplars=None)
            )
        if text_entries:
            groups.append(
                QueryGroup(
                    image_indices=tuple(index for index, _ in text_entries),
                    text_encoding=encoding,
                    text_index=query_id,
                    exemplars=tuple(entry for _, entry in text_entries),
                )
            )
        if visual_entries:
            groups.append(
                QueryGroup(
                    image_indices=tuple(index for index, _ in visual_entries),
                    text_encoding=self._visual_only_encoding_of(),
                    text_index=0,
                    exemplars=tuple(entry for _, entry in visual_entries),
                )
            )
        return groups

    def _run_group(
        self,
        features: Mapping[str, torch.Tensor],
        group: QueryGroup,
        query_id: int,
        class_id: int,
        prediction: Sam3Prediction,
    ) -> None:
        text_row: tuple[torch.Tensor, torch.Tensor] = group.text_encoding.row(group.text_index)
        rows: list[tuple[torch.Tensor, torch.Tensor]] = [text_row] * len(group.image_indices)
        if group.exemplars is not None:
            rows = []
            for image_index, exemplars in zip(group.image_indices, group.exemplars, strict=True):
                geometry: ReferenceGeometry = self._prompt_encoder.geometry(
                    features, image_index, exemplars, prediction.image_sizes[image_index]
                )
                rows.append(
                    (
                        torch.cat([text_row[0], geometry.features]),
                        torch.cat([text_row[1], geometry.attention_mask.to(text_row[1].device)]),
                    )
                )
        prompt_features, prompt_mask = PromptEncoding.padded_rows(rows)
        detector: GraphRuntime = self._towers.detector
        inputs: dict[str, torch.Tensor] = self._select_images(
            features, group.image_indices, len(prediction.image_sizes)
        )
        inputs.update(prompt_features=prompt_features, prompt_mask=prompt_mask)
        outputs: dict[str, torch.Tensor] = detector.run_tensors(detector.select_inputs(inputs))
        segmentation: Sam3ImageSegmentationOutput = Sam3ImageSegmentationOutput(
            pred_masks=cast(torch.FloatTensor, outputs["pred_masks"]),
            pred_boxes=cast(torch.FloatTensor, outputs["pred_boxes"]),
            pred_logits=cast(torch.FloatTensor, outputs["pred_logits"]),
            presence_logits=cast(torch.FloatTensor, outputs["presence_logits"]),
            semantic_seg=cast(torch.FloatTensor, outputs["semantic_seg"]),
        )
        self._collect(segmentation, group.image_indices, query_id, class_id, prediction)

    def _collect(
        self,
        outputs: Sam3ImageSegmentationOutput,
        indices: Sequence[int],
        query_id: int,
        class_id: int,
        prediction: Sam3Prediction,
    ) -> None:
        image_sizes: tuple[ImageSize, ...] = prediction.image_sizes
        target_sizes: list[tuple[int, int]] = [
            (image_sizes[index].height, image_sizes[index].width) for index in indices
        ]
        instances: list[dict[str, torch.Tensor]] = self._processor.post_process_instance_segmentation(
            outputs,
            threshold=self.thresholds.confidence_threshold,
            mask_threshold=self.MASK_THRESHOLD,
            target_sizes=target_sizes,
        )
        for image_index, image_instances, (height, width) in zip(indices, instances, target_sizes, strict=True):
            confidences: FloatArray = image_instances["scores"].float().cpu().numpy().astype(np.float64)
            masks: BoolArray = (
                image_instances["masks"].bool().cpu().numpy().reshape(-1, height, width)
                if len(confidences)
                else np.zeros((0, height, width), dtype=np.bool_)
            )
            query_ids: IntArray = np.full(len(confidences), query_id, dtype=np.int64)
            prediction.add_instances(image_index, masks, confidences, query_ids)
        if prediction.is_semantic_requested:
            semantics: list[object] = self._processor.post_process_semantic_segmentation(
                outputs, target_sizes=target_sizes, return_segmentation_scores=True
            )
            for image_index, semantic in zip(indices, semantics, strict=True):
                scores: object = getattr(semantic, "segmentation_scores", None)
                if not isinstance(scores, torch.Tensor):
                    raise TypeError(f"unexpected semantic segmentation output: {type(semantic)}")
                probabilities: Float32Array = (
                    scores.float()
                    .cpu()
                    .numpy()
                    .reshape(image_sizes[image_index].height, image_sizes[image_index].width)
                )
                prediction.add_semantic(image_index, class_id, probabilities)

    @staticmethod
    def _select_images(
        features: Mapping[str, torch.Tensor], indices: Sequence[int], image_count: int
    ) -> dict[str, torch.Tensor]:
        if list(indices) == list(range(image_count)):
            return dict(features)
        return {
            name: values.index_select(0, torch.tensor(list(indices), dtype=torch.long, device=values.device))
            for name, values in features.items()
        }

    def _encoding_of(self, prompt: Prompt) -> PromptEncoding:
        if self._active_encoding is None or not self._active_encoding.is_for(prompt):
            self._active_encoding = self._prompt_encoder.encode(prompt)
        return self._active_encoding

    def _visual_only_encoding_of(self) -> PromptEncoding:
        if self._visual_only_encoding is None:
            self._visual_only_encoding = self._visual_only_encoder.encode(
                Prompt.from_class_names((PromptEncoder.VISUAL_TEXT,))
            )
        return self._visual_only_encoding
