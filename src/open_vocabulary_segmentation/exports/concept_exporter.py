from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from array_type import FloatArray
from geometry import Box2DFormat, Boxes2D
from inference_engine import Device, GraphExporter, GraphExportSettings, Precision, TorchRuntime
from open_vocabulary_detector import ImageSize, Prompt
from PIL import Image
from transformers import BatchEncoding, Sam3Processor

from ..backends.mask_decoder import SegmenterGraphModule
from ..backends.sam3 import ExemplarTensors, PromptEncoder, PromptEncoding, ReferenceGeometry, Sam3Segmenter
from ..backends.sam3.graphs import Sam3ConceptModules
from ..exemplars import BoxExemplars
from ..options import SegmenterBackend
from ..settings import SegmenterSettings
from .concept_manifest import ConceptExportManifest


class Sam3ConceptOnnxExporter:
    """
    Exports the vision, text, geometry and detector graphs of SAM 3 concept segmentation to ONNX, as files for ONNX
    Runtime or as a Triton model repository.

    The graphs are the modules PyTorch runs, loaded with eager attention, since the decomposition of scaled
    dot-product attention fails to trace the detector. The vision encoder is traced on two blank images with a
    dynamic batch size, the text encoder on two texts with a dynamic text count, the geometry encoder on two boxes of
    one image with a dynamic box count, and the detector on the prompt rows of both images, one with the geometry of
    the boxes, with dynamic image and token counts. The processor and a ``ConceptExportManifest`` are saved in the
    export directory. In a Triton repository, the vision and text encoders take the serving options given, the
    geometry encoder and the detector ``max_batch_size`` 0.
    """

    EXAMPLE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((64, 48), (48, 64))
    EXAMPLE_TEXTS: ClassVar[tuple[str, ...]] = ("object", "thing")
    EXAMPLE_POSITIVE_BOX: ClassVar[tuple[float, float, float, float]] = (4.0, 6.0, 40.0, 30.0)
    EXAMPLE_NEGATIVE_BOX: ClassVar[tuple[float, float, float, float]] = (20.0, 10.0, 60.0, 44.0)
    ATTENTION_IMPLEMENTATION: ClassVar[str] = "eager"
    VISION_ROLE: ClassVar[str] = "vision"
    TEXT_ROLE: ClassVar[str] = "text"
    GEOMETRY_ROLE: ClassVar[str] = "geometry"
    DETECTOR_ROLE: ClassVar[str] = "detector"

    def export(
        self, settings: SegmenterSettings, directory: Path, export_settings: GraphExportSettings
    ) -> ConceptExportManifest:
        """
        Export the graphs of the checkpoint, for Triton as four models of the repository ``directory/model_repository``.

        Parameters
        ----------
        settings : SegmenterSettings
            SAM 3 checkpoint to export, with ``runtime`` ``PYTORCH``.
        directory : Path
            Directory to write; created when missing.
        export_settings : GraphExportSettings
            ONNX files or a Triton model repository, with the names and serving options of its models.

        Returns
        -------
        ConceptExportManifest
            Manifest written into ``directory``.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``, ``backend`` is not ``SAM3``, or a Triton model name is not a valid
            directory name.
        """
        self._check(settings)
        return self._export(settings, directory, export_settings.exporter(directory, settings.weights_path))

    @staticmethod
    def _check(settings: SegmenterSettings) -> None:
        settings.check_exportable()
        if settings.backend is not SegmenterBackend.SAM3:
            raise ValueError(f"only {SegmenterBackend.SAM3} concept segmentation is exported. got {settings.backend}")

    def _export(self, settings: SegmenterSettings, directory: Path, exporter: GraphExporter) -> ConceptExportManifest:
        modules: Sam3ConceptModules = Sam3Segmenter.load_modules(settings.weights_path, self.ATTENTION_IMPLEMENTATION)
        processor: Sam3Processor = Sam3Processor.from_pretrained(settings.weights_path)
        encoder: PromptEncoder = PromptEncoder(
            modules.to_towers(TorchRuntime(Device.CPU, Precision.FLOAT32)), processor
        )
        images: list[Image.Image] = [Image.new("RGB", size) for size in self.EXAMPLE_IMAGE_SIZES]
        pixel_values: torch.Tensor = processor.image_processor(images=images, return_tensors="pt")["pixel_values"]
        tokens: BatchEncoding = processor.tokenizer(
            list(self.EXAMPLE_TEXTS),
            return_tensors="pt",
            padding="max_length",
            max_length=PromptEncoder.TEXT_TOKEN_COUNT,
        )
        features: dict[str, torch.Tensor] = encoder.encode_images(images)
        encoding: PromptEncoding = encoder.encode(Prompt.from_class_names(self.EXAMPLE_TEXTS))
        exemplars: BoxExemplars = BoxExemplars(
            positive_boxes=self._boxes(self.EXAMPLE_POSITIVE_BOX), negative_boxes=self._boxes(self.EXAMPLE_NEGATIVE_BOX)
        )
        image_size: ImageSize = ImageSize.from_image(images[0])
        geometry: ReferenceGeometry = encoder.geometry(features, 0, exemplars, image_size)
        first_row: tuple[torch.Tensor, torch.Tensor] = encoding.row(0)
        prompt_features, prompt_mask = PromptEncoding.padded_rows(
            [
                (torch.cat([first_row[0], geometry.features]), torch.cat([first_row[1], geometry.attention_mask])),
                encoding.row(1),
            ]
        )
        box_inputs: dict[str, torch.Tensor] = self._box_inputs(exemplars, image_size)
        vision_graph: str = self._export_graph(
            exporter, self.VISION_ROLE, modules.vision, {"pixel_values": pixel_values}, is_batched=True
        )
        text_graph: str = self._export_graph(
            exporter,
            self.TEXT_ROLE,
            modules.text,
            {"input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"]},
            is_batched=True,
        )
        geometry_graph: str = self._export_graph(
            exporter,
            self.GEOMETRY_ROLE,
            modules.geometry,
            {**box_inputs, **{name: values[:1] for name, values in features.items()}},
            is_batched=False,
        )
        detector_graph: str = self._export_graph(
            exporter,
            self.DETECTOR_ROLE,
            modules.detector,
            {**features, "prompt_features": prompt_features, "prompt_mask": prompt_mask},
            is_batched=False,
        )
        processor.save_pretrained(str(directory))
        manifest: ConceptExportManifest = ConceptExportManifest(
            source_weights_path=settings.weights_path,
            runtime=exporter.runtime,
            vision=vision_graph,
            text=text_graph,
            geometry=geometry_graph,
            detector=detector_graph,
        )
        manifest.write(directory)
        return manifest

    @staticmethod
    def _boxes(xyxy: tuple[float, float, float, float]) -> Boxes2D[FloatArray]:
        return Boxes2D.register(value=np.array([xyxy], dtype=np.float64), box2d_format=Box2DFormat.XYXY)

    @staticmethod
    def _box_inputs(exemplars: BoxExemplars, image_size: ImageSize) -> dict[str, torch.Tensor]:
        boxes: ExemplarTensors = ExemplarTensors.build((exemplars,), (image_size,))
        return {"boxes": boxes.boxes, "box_labels": boxes.labels}

    @staticmethod
    def _export_graph(
        exporter: GraphExporter,
        role: str,
        module: SegmenterGraphModule,
        inputs: dict[str, torch.Tensor],
        *,
        is_batched: bool,
    ) -> str:
        examples: dict[str, torch.Tensor] = {name: inputs[name].clone() for name in module.input_names}
        return exporter.export(role, module, examples, module.output_names, module.dynamic_axes, is_batched=is_batched)
