from collections.abc import Mapping, Sequence
from typing import ClassVar

import torch
from image_size import ImageSize
from inference_engine import GraphRuntime
from open_vocabulary_detector import Prompt, TextQuery, VisualQuery, VisualReference
from PIL import Image
from transformers import BatchEncoding, BatchFeature, Sam3Processor, Sam3VideoProcessor

from ...exemplars import BoxExemplars
from ...image import RgbImage
from .exemplar_tensors import ExemplarTensors
from .graphs import Sam3ConceptTowers, Sam3TextGraph
from .prompt_encoding import PromptEncoding
from .reference_geometry import ReferenceGeometry


class PromptEncoder:
    """
    Encodes images, and the text and visual queries of a prompt, into the features the SAM 3 detector reads, with the
    vision, text and geometry graphs of ``Sam3ConceptTowers``.

    A text query reads its phrase. A visual query reads the text ``VISUAL_TEXT`` followed by the geometry tokens of
    the boxes of each of its references, encoded on the reference image itself. Box exemplars of a segmented image
    are encoded the same way on that image (``geometry``), so the concept shown on the reference images is found on
    any other image. Rows are padded to the longest query and the padding is masked out.

    The geometry of a reference is kept while consecutive prompts still use it, so editing the phrases of a prompt
    does not encode its reference images again.
    """

    VISUAL_TEXT: ClassVar[str] = "visual"
    TEXT_TOKEN_COUNT: ClassVar[int] = 32

    def __init__(self, towers: Sam3ConceptTowers, processor: Sam3Processor | Sam3VideoProcessor) -> None:
        """
        Parameters
        ----------
        towers : Sam3ConceptTowers
            Graphs of the detector.
        processor : Sam3Processor | Sam3VideoProcessor
            Processor providing the tokenizer and image processor of the checkpoint.
        """
        self._towers: Sam3ConceptTowers = towers
        self._processor: Sam3Processor | Sam3VideoProcessor = processor
        self._geometries: dict[VisualReference, ReferenceGeometry] = {}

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
        """
        texts: tuple[str, ...] = tuple(self._text_of(query) for query in prompt.queries)
        distinct_texts: tuple[str, ...] = tuple(dict.fromkeys(texts))
        geometries: dict[VisualReference, ReferenceGeometry] = {}
        rows: list[tuple[torch.Tensor, torch.Tensor]] = []
        text_features, text_mask = self._encode_texts(distinct_texts)
        for query, text in zip(prompt.queries, texts, strict=True):
            text_index: int = distinct_texts.index(text)
            row_features: list[torch.Tensor] = [text_features[text_index]]
            row_mask: list[torch.Tensor] = [text_mask[text_index]]
            if isinstance(query, VisualQuery):
                for reference in query.references:
                    geometry: ReferenceGeometry = geometries.get(reference) or self._geometry_of(reference)
                    geometries[reference] = geometry
                    row_features.append(geometry.features)
                    row_mask.append(geometry.attention_mask.to(text_mask.device))
            rows.append((torch.cat(row_features), torch.cat(row_mask)))
        features, attention_mask = PromptEncoding.padded_rows(rows)
        self._geometries = geometries
        return PromptEncoding(prompt=prompt, features=features, attention_mask=attention_mask)

    def encode_images(self, images: Sequence[Image.Image]) -> dict[str, torch.Tensor]:
        """
        Image features of a mini-batch, left where the vision graph returns them.

        Parameters
        ----------
        images : Sequence[Image.Image]
            RGB images of any size.

        Returns
        -------
        dict[str, torch.Tensor]
            Outputs of the vision graph, the batch first.
        """
        image_inputs: BatchFeature = self._processor.image_processor(images=list(images), return_tensors="pt")
        return self._towers.vision.run_tensors({"pixel_values": image_inputs["pixel_values"]})

    def geometry(
        self,
        features: Mapping[str, torch.Tensor],
        image_index: int,
        exemplars: BoxExemplars,
        image_size: ImageSize,
    ) -> ReferenceGeometry:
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
        ReferenceGeometry
            One token per box followed by the CLS token.
        """
        graph: GraphRuntime = self._towers.geometry
        boxes: ExemplarTensors = ExemplarTensors.build((exemplars,), (image_size,))
        inputs: dict[str, torch.Tensor] = {
            name: values[image_index : image_index + 1] for name, values in features.items()
        }
        inputs.update(boxes=boxes.boxes, box_labels=boxes.labels)
        outputs: dict[str, torch.Tensor] = graph.run_tensors(graph.select_inputs(inputs))
        return ReferenceGeometry(
            features=outputs["geometry_features"][0], attention_mask=outputs["geometry_mask"][0].long()
        )

    def _text_of(self, query: TextQuery | VisualQuery) -> str:
        match query:
            case TextQuery(text=text):
                return text
            case VisualQuery():
                return self.VISUAL_TEXT

    def _encode_texts(self, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        text_inputs: BatchEncoding = self._processor.tokenizer(
            list(texts), return_tensors="pt", padding="max_length", max_length=self.TEXT_TOKEN_COUNT
        )
        input_ids: torch.Tensor = text_inputs["input_ids"]
        attention_mask: torch.Tensor = text_inputs["attention_mask"]
        outputs: dict[str, torch.Tensor] = self._towers.text.run_tensors(
            {"input_ids": input_ids, "attention_mask": attention_mask}
        )
        features: torch.Tensor = outputs[Sam3TextGraph.OUTPUT_NAMES[0]]
        return features, attention_mask.to(features.device)

    def _geometry_of(self, reference: VisualReference) -> ReferenceGeometry:
        cached: ReferenceGeometry | None = self._geometries.get(reference)
        if cached is not None:
            return cached
        image: Image.Image = RgbImage.from_input(reference.image)
        return self.geometry(
            self.encode_images([image]), 0, BoxExemplars(positive_boxes=reference.boxes), ImageSize.from_image(image)
        )
