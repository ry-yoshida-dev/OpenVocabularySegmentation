from collections.abc import Mapping, Sequence
from typing import ClassVar

import numpy as np
import torch
from array_type import Float64Array, Int64Array
from image_container import HighBitDepth, PILImageContainer
from image_tools import ImageSize
from inference_engine import ModelRuntime
from open_vocabulary_detector import Prompt, TextQuery, VisualQuery, VisualReference
from PIL import Image
from transformers import BatchEncoding, BatchFeature, Sam3Processor, Sam3VideoProcessor

from .....prompt import BoxExemplars
from .parts import Sam3ConceptParts, Sam3TextModule, Sam3VisionModule
from .prompt_encoding import PromptEncoding
from .prompt_tokens import PromptTokens


class PromptEncoder:
    """
    Encodes images, and the text and visual queries of a prompt, into the features the SAM 3 detector reads, with the
    vision, text and geometry parts of ``Sam3ConceptParts``.

    A text query reads its phrase. A visual query reads the text ``VISUAL_TEXT`` followed by the geometry tokens of
    the boxes of each of its references, encoded on the reference image itself. Box exemplars of a segmented image
    are encoded the same way on that image (``geometry``), so the concept shown on the reference images is found on
    any other image. Rows are padded to the longest query and the padding is masked out. The CLS token that ends the
    prompt of an image without exemplars comes with its features (``cls_token``).

    The geometry of a reference is kept while consecutive prompts still use it, so editing the phrases of a prompt
    does not encode its reference images again.
    """

    VISUAL_TEXT: ClassVar[str] = "visual"
    TEXT_TOKEN_COUNT: ClassVar[int] = 32

    def __init__(self, parts: Sam3ConceptParts[ModelRuntime], processor: Sam3Processor | Sam3VideoProcessor) -> None:
        """
        Parameters
        ----------
        parts : Sam3ConceptParts[ModelRuntime]
            Parts of the detector.
        processor : Sam3Processor | Sam3VideoProcessor
            Processor providing the tokenizer and image processor of the checkpoint.
        """
        self._parts: Sam3ConceptParts[ModelRuntime] = parts
        self._processor: Sam3Processor | Sam3VideoProcessor = processor
        self._geometries: dict[VisualReference, PromptTokens] = {}

    def encode(self, prompt: Prompt) -> PromptEncoding:
        """
        Prompt features of every query of a prompt.

        Parameters
        ----------
        prompt : Prompt
            Classes with their text and visual queries.

        Returns
        -------
        PromptEncoding
            One padded row per query, in query-id order.

        Raises
        ------
        ValueError
            If a text query has more than ``TEXT_TOKEN_COUNT`` tokens.
        """
        texts: tuple[str, ...] = tuple(self._text_of(query) for query in prompt.queries)
        distinct_texts: tuple[str, ...] = tuple(dict.fromkeys(texts))
        geometries: dict[VisualReference, PromptTokens] = {}
        rows: list[PromptTokens] = []
        text_features, text_mask = self._encode_texts(distinct_texts)
        for query, text in zip(prompt.queries, texts, strict=True):
            text_index: int = distinct_texts.index(text)
            parts: list[PromptTokens] = [
                PromptTokens(features=text_features[text_index], attention_mask=text_mask[text_index])
            ]
            if isinstance(query, VisualQuery):
                for reference in query.references:
                    geometry: PromptTokens = geometries.get(reference) or self._geometry_of(reference)
                    geometries[reference] = geometry
                    parts.append(geometry)
            rows.append(PromptTokens.joined(parts))
        features, attention_mask = PromptEncoding.padded_rows(rows)
        self._geometries = geometries
        return PromptEncoding(prompt=prompt, features=features, attention_mask=attention_mask)

    def encode_images(self, images: Sequence[Image.Image]) -> dict[str, torch.Tensor]:
        """
        Image features of a mini-batch, left where the vision part returns them.

        Parameters
        ----------
        images : Sequence[Image.Image]
            RGB images of any size.

        Returns
        -------
        dict[str, torch.Tensor]
            Outputs of the vision part, the batch first.
        """
        image_inputs: BatchFeature = self._processor.image_processor(images=list(images), return_tensors="pt")
        return self._parts.vision.run_tensors({"pixel_values": image_inputs["pixel_values"]})

    def geometry(
        self,
        features: Mapping[str, torch.Tensor],
        image_index: int,
        exemplars: BoxExemplars,
        image_size: ImageSize,
    ) -> PromptTokens:
        """
        Geometry tokens of box exemplars, encoded on their image.

        Parameters
        ----------
        features : Mapping[str, torch.Tensor]
            Image features of a mini-batch, from ``encode_images``.
        image_index : int
            Index of the image of the boxes in the mini-batch.
        exemplars : BoxExemplars
            Boxes on the image.
        image_size : ImageSize
            Size of the image.

        Returns
        -------
        PromptTokens
            One token per box followed by the CLS token.
        """
        part: ModelRuntime = self._parts.geometry
        inputs: dict[str, torch.Tensor] = {
            name: values[image_index : image_index + 1] for name, values in features.items()
        }
        inputs.update(self.box_inputs(exemplars, image_size))
        outputs: dict[str, torch.Tensor] = part.run_tensors(part.select_inputs(inputs))
        return PromptTokens(features=outputs["geometry_features"][0], attention_mask=outputs["geometry_mask"][0].long())

    @staticmethod
    def cls_token(features: Mapping[str, torch.Tensor], image_index: int) -> PromptTokens:
        """
        Geometry token of an image without box exemplars.

        Parameters
        ----------
        features : Mapping[str, torch.Tensor]
            Image features of a mini-batch, from ``encode_images``.
        image_index : int
            Index of the image in the mini-batch.

        Returns
        -------
        PromptTokens
            The CLS token.
        """
        token: torch.Tensor = features[Sam3VisionModule.CLS_TOKEN_NAME][image_index]
        return PromptTokens(features=token, attention_mask=torch.ones(1, dtype=torch.long, device=token.device))

    @staticmethod
    def box_inputs(exemplars: BoxExemplars, image_size: ImageSize) -> dict[str, torch.Tensor]:
        """
        Box exemplars of one image in the layout the geometry part reads.

        Parameters
        ----------
        exemplars : BoxExemplars
            Boxes on the image.
        image_size : ImageSize
            Size of the image.

        Returns
        -------
        dict[str, torch.Tensor]
            ``boxes``, normalized by the image size as ``(cx, cy, w, h)`` in float32, shape (1, M, 4), and
            ``box_labels``, ``1`` for positive and ``0`` for negative boxes, shape (1, M), on the CPU.
        """
        normalized: Float64Array = exemplars.xyxy / np.array(
            [image_size.width, image_size.height, image_size.width, image_size.height], dtype=np.float64
        )
        centers: Float64Array = (normalized[:, :2] + normalized[:, 2:]) / 2.0
        extents: Float64Array = normalized[:, 2:] - normalized[:, :2]
        boxes: Float64Array = np.concatenate([centers, extents], axis=1)
        labels: Int64Array = exemplars.is_positive.astype(np.int64)
        return {
            "boxes": torch.from_numpy(boxes.astype(np.float32))[None],
            "box_labels": torch.from_numpy(labels)[None],
        }

    def _text_of(self, query: TextQuery | VisualQuery) -> str:
        match query:
            case TextQuery(text=text):
                return text
            case VisualQuery():
                return self.VISUAL_TEXT

    def _encode_texts(self, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        for text, token_ids in zip(texts, self._processor.tokenizer(list(texts))["input_ids"], strict=True):
            if len(token_ids) > self.TEXT_TOKEN_COUNT:
                raise ValueError(
                    f"SAM 3 reads at most {self.TEXT_TOKEN_COUNT} tokens per text. got {len(token_ids)} for {text!r}"
                )
        text_inputs: BatchEncoding = self._processor.tokenizer(
            list(texts), return_tensors="pt", padding="max_length", max_length=self.TEXT_TOKEN_COUNT
        )
        input_ids: torch.Tensor = text_inputs["input_ids"]
        attention_mask: torch.Tensor = text_inputs["attention_mask"]
        outputs: dict[str, torch.Tensor] = self._parts.text.run_tensors(
            {"input_ids": input_ids, "attention_mask": attention_mask}
        )
        features: torch.Tensor = outputs[Sam3TextModule.OUTPUT_NAMES[0]]
        return features, attention_mask.to(features.device)

    def _geometry_of(self, reference: VisualReference) -> PromptTokens:
        cached: PromptTokens | None = self._geometries.get(reference)
        if cached is not None:
            return cached
        image: Image.Image = PILImageContainer.from_input(reference.image, high_bit_depth=HighBitDepth.STRETCH).value
        return self.geometry(
            self.encode_images([image]), 0, BoxExemplars(positive_boxes=reference.boxes), ImageSize.from_image(image)
        )
