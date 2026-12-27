from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from array_type import FloatArray
from geometry import Box2DFormat, Boxes2D
from inference_engine import Device, OnnxCheckpointExporter, OnnxExportSettings, Precision, TorchRuntime
from model_loader.transformers import TransformersLoader
from open_vocabulary_detector import ImageSize, Prompt
from PIL import Image
from transformers import BatchEncoding, Sam3Processor

from ....exemplars import BoxExemplars
from ....options import SegmenterBackend
from ....settings import SegmenterSettings
from ..exemplar_tensors import ExemplarTensors
from ..graphs import Sam3ConceptModules
from ..prompt_encoder import PromptEncoder
from ..prompt_encoding import PromptEncoding
from ..reference_geometry import ReferenceGeometry
from ..segmenter import Sam3Segmenter
from .manifest import ConceptExportManifest
from .source import ConceptExportSource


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

    Box-prompted backends have no graphs of their own: ``PromptableSegmenterOnnxExporter`` exports their
    ``promptable_settings()``.
    """

    EXAMPLE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((64, 48), (48, 64))
    EXAMPLE_TEXTS: ClassVar[tuple[str, ...]] = ("object", "thing")
    EXAMPLE_POSITIVE_BOX: ClassVar[tuple[float, float, float, float]] = (4.0, 6.0, 40.0, 30.0)
    EXAMPLE_NEGATIVE_BOX: ClassVar[tuple[float, float, float, float]] = (20.0, 10.0, 60.0, 44.0)
    ATTENTION_IMPLEMENTATION: ClassVar[str] = "eager"

    def export(
        self, settings: SegmenterSettings, directory: Path, export_settings: OnnxExportSettings | None = None
    ) -> ConceptExportManifest:
        """
        Export the graphs of the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights_path`` and the exported ``execution.runtime``.
        Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        settings : SegmenterSettings
            SAM 3 checkpoint to export; ``execution`` is ignored, the graphs are float32.
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten. A Triton model
            repository goes into its ``ConceptExportManifest.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : OnnxExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.

        Returns
        -------
        ConceptExportManifest
            Manifest saved with the graphs.

        Raises
        ------
        ValueError
            If ``execution.runtime`` is not ``PYTORCH``, ``backend`` is not ``SAM3``, or the Triton model names are not
            valid directory names.
        """
        settings.execution.check_exportable()
        if settings.backend is not SegmenterBackend.SAM3:
            raise ValueError(
                f"only {SegmenterBackend.SAM3} concept segmentation is exported; box-prompted backends export their "
                + f"promptable_settings() with PromptableSegmenterOnnxExporter. got {settings.backend}"
            )
        loader: TransformersLoader = settings.checkpoint_loader()
        modules: Sam3ConceptModules = Sam3Segmenter.load_modules(loader, self.ATTENTION_IMPLEMENTATION)
        processor: Sam3Processor = Sam3Processor.from_pretrained(**loader.keywords)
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
        exporter: OnnxCheckpointExporter = (
            OnnxExportSettings() if export_settings is None else export_settings
        ).exporter(directory, settings.weights_path)
        return exporter.export_checkpoint(
            ConceptExportSource(
                settings=settings,
                modules=modules,
                processor=processor,
                vision_inputs={"pixel_values": pixel_values},
                text_inputs={"input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"]},
                geometry_inputs={**box_inputs, **{name: values[:1] for name, values in features.items()}},
                detector_inputs={**features, "prompt_features": prompt_features, "prompt_mask": prompt_mask},
            )
        )

    @staticmethod
    def _boxes(xyxy: tuple[float, float, float, float]) -> Boxes2D[FloatArray]:
        return Boxes2D.register(value=np.array([xyxy], dtype=np.float64), box2d_format=Box2DFormat.XYXY)

    @staticmethod
    def _box_inputs(exemplars: BoxExemplars, image_size: ImageSize) -> dict[str, torch.Tensor]:
        boxes: ExemplarTensors = ExemplarTensors.build((exemplars,), (image_size,))
        return {"boxes": boxes.boxes, "box_labels": boxes.labels}
