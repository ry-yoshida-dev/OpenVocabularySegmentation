import dataclasses
from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import Device, OnnxCheckpointExporter, OnnxExportSettings, Precision, TorchRuntime
from model_loader.transformers import TransformersLoader
from PIL import Image

from ....object_prompt import ObjectPrompt
from ....options import PromptableBackend
from ....promptable import EncodedImage, PromptableSegmenter, PromptableSegmenterSettings
from ..modules import MaskDecoderModules
from ..pretrained_processor import PretrainedProcessor
from ..segmenter import MaskDecoderSegmenter
from .manifest import PromptableExportManifest
from .source import PromptableExportSource


class PromptableSegmenterOnnxExporter:
    """
    Exports the image encoder and the one-mask and three-mask decoders of a SAM-family checkpoint to ONNX, as files
    for ONNX Runtime or as a Triton model repository.

    The graphs are the modules PyTorch runs: the image encoder is traced on a mini-batch of two images with a dynamic
    batch size, the decoders on two prompts of two points each with dynamic prompt and token counts, built by the
    segmenter itself. The processor and a ``PromptableExportManifest`` are saved in the export directory, which the
    client keeps in either case. Florence-2 generates text and is not exported.
    """

    EXPORTABLE_BACKENDS: ClassVar[frozenset[PromptableBackend]] = frozenset(
        {PromptableBackend.SAM, PromptableBackend.SAM2, PromptableBackend.SAM3, PromptableBackend.EDGETAM}
    )
    EXAMPLE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((64, 48), (48, 64))
    EXAMPLE_POINTS: ClassVar[tuple[tuple[tuple[float, float], tuple[float, float]], ...]] = (
        ((10.0, 12.0), (30.0, 20.0)),
        ((20.0, 30.0), (5.0, 40.0)),
    )

    def export(
        self, settings: PromptableSegmenterSettings, directory: Path, export_settings: OnnxExportSettings | None = None
    ) -> PromptableExportManifest:
        """
        Export the graphs of the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights_path`` and the exported ``execution.runtime``.
        Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            Checkpoint to export; ``execution`` is ignored, the graphs are float32.
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten. A Triton model
            repository goes into its ``PromptableExportManifest.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : OnnxExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.

        Returns
        -------
        PromptableExportManifest
            Manifest saved with the graphs.

        Raises
        ------
        ValueError
            If ``execution.runtime`` is not ``PYTORCH``, ``backend`` is not exportable, or the Triton model names are
            not valid directory names.
        """
        settings.execution.check_exportable()
        segmenter_class: type[MaskDecoderSegmenter[PretrainedProcessor]] = self._segmenter_class(settings)
        loader: TransformersLoader = settings.checkpoint_loader()
        modules: MaskDecoderModules = segmenter_class.load_modules(loader)
        cpu_settings: PromptableSegmenterSettings = dataclasses.replace(
            settings, execution=dataclasses.replace(settings.execution, device=Device.CPU, precision=Precision.FLOAT32)
        )
        segmenter: MaskDecoderSegmenter[PretrainedProcessor] = segmenter_class(
            cpu_settings, modules.to_towers(TorchRuntime(Device.CPU, Precision.FLOAT32))
        )
        encodings: list[EncodedImage] = segmenter.encode_images(
            [Image.new("RGB", size) for size in self.EXAMPLE_IMAGE_SIZES]
        )
        input_size: int = encodings[0].frame.input_size
        pixel_values: torch.Tensor = torch.zeros(len(encodings), 3, input_size, input_size)
        decoder_inputs: dict[str, torch.Tensor] = self._decoder_example(segmenter, encodings[0])
        exporter: OnnxCheckpointExporter = (
            OnnxExportSettings() if export_settings is None else export_settings
        ).exporter(directory, settings.weights_path)
        return exporter.export_checkpoint(
            PromptableExportSource(
                settings=settings,
                modules=modules,
                processor=segmenter_class.load_processor(loader),
                pixel_values=pixel_values,
                decoder_inputs=decoder_inputs,
            )
        )

    def _segmenter_class(
        self, settings: PromptableSegmenterSettings
    ) -> type[MaskDecoderSegmenter[PretrainedProcessor]]:
        if settings.backend not in self.EXPORTABLE_BACKENDS:
            raise ValueError(
                f"{settings.backend} segmenters cannot be exported to ONNX. "
                + f"exportable: {sorted(backend.value for backend in self.EXPORTABLE_BACKENDS)}"
            )
        segmenter_class: type[PromptableSegmenter] = settings.segmenter_class()
        if not MaskDecoderSegmenter.is_class_of(segmenter_class):
            raise TypeError(f"{settings.backend} segmenters have no graphs to export.")
        return segmenter_class

    def _decoder_example(
        self, segmenter: MaskDecoderSegmenter[PretrainedProcessor], encoding: EncodedImage
    ) -> dict[str, torch.Tensor]:
        prompts: list[ObjectPrompt] = [
            ObjectPrompt.from_coordinates(positive_points=[positive], negative_points=[negative])
            for positive, negative in self.EXAMPLE_POINTS
        ]
        return segmenter.decoder_inputs(encoding, prompts)
