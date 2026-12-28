from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import numpy as np
import torch
from array_type import FloatArray
from geometry import Box2DFormat, Boxes2D
from image_tools import ImageSize
from inference_engine import Device, OnnxCheckpointSource, OnnxModelSource, Precision, RuntimeKind, TorchDevicePlacement
from open_vocabulary_detector import Prompt
from PIL import Image
from transformers import BatchEncoding, Sam3Processor

from .....exemplars import BoxExemplars
from ....parts import SegmenterModule
from ...parts import Sam3ConceptParts
from ...prompt_encoder import PromptEncoder
from ...prompt_encoding import PromptEncoding
from ...prompt_tokens import PromptTokens
from ..manifest import ConceptExportManifest


@dataclass(frozen=True, kw_only=True, eq=False)
class ConceptOnnxSource(OnnxCheckpointSource[ConceptExportManifest]):
    """
    What is exported of a loaded SAM 3 checkpoint: its vision, text and geometry encoders, its detector and its
    processor.

    The vision encoder is traced on two blank images, the text encoder on two texts, the geometry encoder on two boxes
    of one image, and the detector on the prompt rows of both images, one with the geometry of the boxes. In a Triton
    repository, the geometry encoder and the detector get ``max_batch_size`` 0.

    Attributes
    ----------
    source_weights_path : str
        Checkpoint the modules come from.
    modules : Sam3ConceptParts[SegmenterModule]
        Modules to export, loaded with eager attention.
    processor : Sam3Processor
        Tokenizer and image processor of the checkpoint.
    """

    IMAGE_SIZES: ClassVar[Sequence[tuple[int, int]]] = ((64, 48), (48, 64))
    TEXTS: ClassVar[Sequence[str]] = ("object", "thing")
    POSITIVE_BOX: ClassVar[Sequence[float]] = (4.0, 6.0, 40.0, 30.0)
    NEGATIVE_BOX: ClassVar[Sequence[float]] = (20.0, 10.0, 60.0, 44.0)

    source_weights_path: str
    modules: Sam3ConceptParts[SegmenterModule]
    processor: Sam3Processor

    @override
    def models(self) -> dict[str, OnnxModelSource]:
        """
        The four modules with their example inputs, each made by the modules before it.

        Returns
        -------
        dict[str, OnnxModelSource]
            Models by their field of ``ConceptExportManifest``.
        """
        encoder: PromptEncoder = PromptEncoder(
            self.modules.to_runtime(TorchDevicePlacement(Device.CPU, Precision.FLOAT32)), self.processor
        )
        images: list[Image.Image] = [Image.new("RGB", size) for size in self.IMAGE_SIZES]
        image_size: ImageSize = ImageSize.from_image(images[0])
        pixel_values: torch.Tensor = self.processor.image_processor(images=images, return_tensors="pt")["pixel_values"]
        tokens: BatchEncoding = self.processor.tokenizer(
            list(self.TEXTS), return_tensors="pt", padding="max_length", max_length=PromptEncoder.TEXT_TOKEN_COUNT
        )
        features: dict[str, torch.Tensor] = encoder.encode_images(images)
        encoding: PromptEncoding = encoder.encode(Prompt.from_class_names(self.TEXTS))
        exemplars: BoxExemplars = BoxExemplars(
            positive_boxes=self._boxes(self.POSITIVE_BOX), negative_boxes=self._boxes(self.NEGATIVE_BOX)
        )
        geometry: PromptTokens = encoder.geometry(features, 0, exemplars, image_size)
        prompt_features, prompt_mask = PromptEncoding.padded_rows(
            [PromptTokens.joined((encoding.row(0), geometry)), encoding.row(1)]
        )
        return {
            "vision": self.modules.vision.onnx_source({"pixel_values": pixel_values}, is_batched=True),
            "text": self.modules.text.onnx_source(
                {"input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"]}, is_batched=True
            ),
            "geometry": self.modules.geometry.onnx_source(
                {
                    **PromptEncoder.box_inputs(exemplars, image_size),
                    **{name: values[:1] for name, values in features.items()},
                },
                is_batched=False,
            ),
            "detector": self.modules.detector.onnx_source(
                {**features, "prompt_features": prompt_features, "prompt_mask": prompt_mask}, is_batched=False
            ),
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        """
        Save the processor.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        runtime : RuntimeKind
            Runtime the models were exported for.
        model_names : Mapping[str, str]
            Name to record of every model, by role.
        """
        self.processor.save_pretrained(str(directory))

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> ConceptExportManifest:
        """
        Record the checkpoint and the models.

        Parameters
        ----------
        runtime : RuntimeKind
            Runtime the models were exported for.
        model_names : Mapping[str, str]
            Name to record of every model, by role.

        Returns
        -------
        ConceptExportManifest
            Manifest of the export.
        """
        return ConceptExportManifest.of_models(self.source_weights_path, runtime, model_names)

    @staticmethod
    def _boxes(xyxy: Sequence[float]) -> Boxes2D[FloatArray]:
        return Boxes2D.register(value=np.array([xyxy], dtype=np.float64), box2d_format=Box2DFormat.XYXY)
