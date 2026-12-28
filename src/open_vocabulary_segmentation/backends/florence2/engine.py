from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Self, cast

import torch
from array_type import BoolArray
from image_tools import ImageSize
from inference_engine import HostUploader, RuntimeSettings, TorchDevicePlacement
from open_vocabulary_detector.backends.florence2 import LocationParser, TaskTextWriter
from PIL import Image
from transformers import BatchEncoding, BatchFeature, Florence2ForConditionalGeneration, Florence2Processor
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling

from ...loading.checkpoint import Checkpoint
from .detected_region import DetectedRegion
from .location_token_writer import LocationTokenWriter
from .polygon_parser import PolygonParser
from .polygon_rasterizer import PolygonRasterizer


@dataclass(eq=False)
class Florence2Engine:
    """
    Florence-2 tasks shared by the Florence-2 segmenters, backed by ``transformers.Florence2ForConditionalGeneration``.

    Florence-2 is generative: every task is a beam search (``BEAM_COUNT`` beams, up to ``MAX_NEW_TOKENS`` tokens)
    writing boxes or polygons as location tokens. ``<OPEN_VOCABULARY_DETECTION>`` writes the boxes of every instance
    of a phrase, ``<REGION_TO_SEGMENTATION>`` the polygon of a box, and ``<REFERRING_EXPRESSION_SEGMENTATION>`` the
    polygons of the single object a phrase refers to. Region generations are batched by ``REGION_CHUNK_SIZE``.
    Every task reads the image features of ``encode_images``, so an image is encoded once for all its phrases and
    boxes.

    Attributes
    ----------
    model : Florence2ForConditionalGeneration
        Model prepared by ``device_placement``.
    processor : Florence2Processor
        Processor of the checkpoint of the model.
    device_placement : TorchDevicePlacement
        Device and dtype the model runs with.
    """

    MODEL_TYPES: ClassVar[frozenset[str]] = frozenset({"florence2"})
    DETECTION_TASK_TOKEN: ClassVar[str] = "<OPEN_VOCABULARY_DETECTION>"
    REGION_SEGMENTATION_TASK_TOKEN: ClassVar[str] = "<REGION_TO_SEGMENTATION>"
    REFERRING_SEGMENTATION_TASK_TOKEN: ClassVar[str] = "<REFERRING_EXPRESSION_SEGMENTATION>"
    MAX_NEW_TOKENS: ClassVar[int] = 1024
    BEAM_COUNT: ClassVar[int] = 3
    REGION_CHUNK_SIZE: ClassVar[int] = 8

    model: Florence2ForConditionalGeneration
    processor: Florence2Processor
    device_placement: TorchDevicePlacement
    _task_text_writer: TaskTextWriter = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._task_text_writer = TaskTextWriter(self.processor)

    @classmethod
    def from_checkpoint(cls, checkpoint: Checkpoint, execution: RuntimeSettings) -> Self:
        """
        Load Florence-2 and prepare it to run with PyTorch.

        Parameters
        ----------
        checkpoint : Checkpoint
            Checkpoint to load.
        execution : RuntimeSettings
            Device and precision to run the model with.

        Returns
        -------
        Self
            Loaded engine.

        Raises
        ------
        ValueError
            If the checkpoint is not one of ``MODEL_TYPES``.
        """
        checkpoint.require_model_type(cls.MODEL_TYPES)
        device_placement: TorchDevicePlacement = TorchDevicePlacement(execution.device, execution.precision)
        model: Florence2ForConditionalGeneration = checkpoint.load_model(Florence2ForConditionalGeneration)
        device_placement.prepare_model(model)
        return cls(
            model=model, processor=checkpoint.load_processor(Florence2Processor), device_placement=device_placement
        )

    def preprocess(self, images: Sequence[Image.Image]) -> torch.Tensor:
        """
        Resize and normalize RGB images for the vision encoder.

        Parameters
        ----------
        images : Sequence[Image.Image]
            RGB images.

        Returns
        -------
        torch.Tensor
            Pixel values on the device of the placement and dtype, shape (B, C, S, S).
        """
        image_inputs: BatchFeature = self.processor.image_processor(images=list(images), return_tensors="pt")
        return self.device_placement.to_model_input(image_inputs["pixel_values"])

    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Encode preprocessed images into the features every task reads.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Preprocessed images, shape (B, C, S, S).

        Returns
        -------
        torch.Tensor
            Features of each image as the language model embeds them, shape (B, F, D).

        Raises
        ------
        TypeError
            If the model returns no projected image features.
        """
        with torch.inference_mode():
            outputs: object = cast(object, self.model.get_image_features(pixel_values))
        if not isinstance(outputs, BaseModelOutputWithPooling) or outputs.pooler_output is None:
            raise TypeError(f"unexpected image encoder output: {type(outputs)}")
        return outputs.pooler_output

    def detect_regions(self, image_features: torch.Tensor, query_texts: Sequence[str]) -> list[DetectedRegion]:
        """
        Detect every instance of every phrase, one generation per phrase over the images.

        Parameters
        ----------
        image_features : torch.Tensor
            Features of ``encode_images``, shape (B, F, D).
        query_texts : Sequence[str]
            Phrases in query-id order.

        Returns
        -------
        list[DetectedRegion]
            Boxes with their image and query.
        """
        regions: list[DetectedRegion] = []
        image_count: int = int(image_features.shape[0])
        for query_id, query_text in enumerate(query_texts):
            generated_texts: list[str] = self._generate(
                image_features,
                [self._task_text_writer.write(self.DETECTION_TASK_TOKEN, query_text.strip())] * image_count,
            )
            for image_index, generated_text in enumerate(generated_texts):
                regions.extend(
                    DetectedRegion(image_index=image_index, query_id=query_id, normalized_xyxy=normalized_xyxy)
                    for normalized_xyxy in LocationParser.parse(generated_text)
                )
        return regions

    def segment_regions(
        self,
        image_features: torch.Tensor,
        regions: Sequence[DetectedRegion],
        image_sizes: Sequence[ImageSize],
        chunk_size: int | None = None,
    ) -> list[BoolArray]:
        """
        Write the polygon of every box and fill it into a mask.

        Parameters
        ----------
        image_features : torch.Tensor
            Features of ``encode_images``, shape (B, F, D).
        regions : Sequence[DetectedRegion]
            Boxes with their image.
        image_sizes : Sequence[ImageSize]
            Size of each image.
        chunk_size : int | None, optional
            Regions generated together; ``None`` uses ``REGION_CHUNK_SIZE``.

        Returns
        -------
        list[BoolArray]
            Mask of each region over its image, shape (H, W) each, in region order.
        """
        regions_per_chunk: int = self.REGION_CHUNK_SIZE if chunk_size is None else chunk_size
        masks: list[BoolArray] = []
        for start in range(0, len(regions), regions_per_chunk):
            chunk: Sequence[DetectedRegion] = regions[start : start + regions_per_chunk]
            image_indices: torch.Tensor = HostUploader.tensor(
                [region.image_index for region in chunk], torch.int64, image_features.device
            )
            generated_texts: list[str] = self._generate(
                image_features.index_select(0, image_indices),
                [
                    self._task_text_writer.write(
                        self.REGION_SEGMENTATION_TASK_TOKEN, LocationTokenWriter.encode_box(region.normalized_xyxy)
                    )
                    for region in chunk
                ],
            )
            masks.extend(
                PolygonRasterizer.rasterize(PolygonParser.parse(generated_text), image_sizes[region.image_index])
                for region, generated_text in zip(chunk, generated_texts, strict=True)
            )
        return masks

    def segment_referred(
        self, image_features: torch.Tensor, query_texts: Sequence[str], image_sizes: Sequence[ImageSize]
    ) -> list[list[BoolArray]]:
        """
        Segment the single object each phrase refers to, one generation per phrase over the images.

        Parameters
        ----------
        image_features : torch.Tensor
            Features of ``encode_images``, shape (B, F, D).
        query_texts : Sequence[str]
            Referring phrases in query-id order.
        image_sizes : Sequence[ImageSize]
            Size of each image.

        Returns
        -------
        list[list[BoolArray]]
            For each image, the mask of each phrase in query-id order, shape (H, W) each; empty when the model
            writes no polygon.
        """
        image_count: int = int(image_features.shape[0])
        masks: list[list[BoolArray]] = [[] for _ in range(image_count)]
        for query_text in query_texts:
            generated_texts: list[str] = self._generate(
                image_features,
                [self._task_text_writer.write(self.REFERRING_SEGMENTATION_TASK_TOKEN, query_text.strip())]
                * image_count,
            )
            for image_index, generated_text in enumerate(generated_texts):
                masks[image_index].append(
                    PolygonRasterizer.rasterize(PolygonParser.parse(generated_text), image_sizes[image_index])
                )
        return masks

    def _generate(self, image_features: torch.Tensor, task_texts: Sequence[str]) -> list[str]:
        encoding: BatchEncoding = self.processor.tokenizer(
            list(task_texts), add_special_tokens=False, padding=True, return_tensors="pt"
        )
        self._check_tokens(encoding["input_ids"], int(image_features.shape[1]), task_texts)
        input_ids: torch.Tensor = self.device_placement.to_device(encoding["input_ids"])
        attention_mask: torch.Tensor = self.device_placement.to_device(encoding["attention_mask"])
        generate: Callable[..., torch.Tensor] = cast(
            Callable[..., torch.Tensor], cast(torch.nn.Module, self.model).generate
        )
        with torch.inference_mode():
            generated_ids: torch.Tensor = generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                encoder_outputs=self._encode_tasks(input_ids, attention_mask, image_features),
                max_new_tokens=self.MAX_NEW_TOKENS,
                num_beams=self.BEAM_COUNT,
                do_sample=False,
            )
        generated_texts: list[str] = self.processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=False)
        return generated_texts

    def _check_tokens(self, input_ids: torch.Tensor, image_token_count: int, task_texts: Sequence[str]) -> None:
        # The model itself fails with errors about tensor indices and shapes that do not name the text.
        position_count: int = int(self.model.config.get_text_config().max_position_embeddings)
        if input_ids.shape[1] > position_count:
            raise ValueError(
                f"Florence-2 reads at most {position_count} tokens of image and text. got {input_ids.shape[1]} for "
                + f"{max(task_texts, key=len)!r}"
            )
        placeholder_counts: torch.Tensor = (input_ids == self.model.config.image_token_id).sum(dim=1)
        if not bool((placeholder_counts == image_token_count).all()):
            raise ValueError(
                f"a text must not contain the image token {self.processor.image_token!r}. got {list(task_texts)}"
            )

    def _encode_tasks(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, image_features: torch.Tensor
    ) -> BaseModelOutput:
        # ``generate`` given pixels would encode the images again for every phrase and box.
        embeddings: torch.Tensor = self.model.get_input_embeddings()(input_ids)
        is_placeholder: torch.Tensor = self.model.get_placeholder_mask(
            cast(torch.LongTensor, input_ids),
            inputs_embeds=cast(torch.FloatTensor, embeddings),
            image_features=cast(torch.FloatTensor, image_features),
        )
        language_encoder: torch.nn.Module = cast(torch.nn.Module, self.model.get_encoder())
        encoded: object = cast(
            object,
            language_encoder(
                inputs_embeds=embeddings.masked_scatter(is_placeholder, image_features), attention_mask=attention_mask
            ),
        )
        if not isinstance(encoded, BaseModelOutput):
            raise TypeError(f"unexpected language encoder output: {type(encoded)}")
        return encoded
