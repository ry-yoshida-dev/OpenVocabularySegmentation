import dataclasses
from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import Device, GraphExporter, GraphExportSettings, Precision, TorchRuntime
from PIL import Image

from ..backends.mask_decoder import MaskDecoderModules, MaskDecoderSegmenter, PretrainedProcessor, SegmenterGraphModule
from ..object_prompt import ObjectPrompt
from ..options import PromptableBackend
from ..promptable import EncodedImage, PromptableSegmenter, PromptableSegmenterSettings
from .manifest import PromptableExportManifest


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
    IMAGE_ENCODER_ROLE: ClassVar[str] = "image_encoder"
    SINGLE_MASK_DECODER_ROLE: ClassVar[str] = "single_mask_decoder"
    MULTI_MASK_DECODER_ROLE: ClassVar[str] = "multi_mask_decoder"

    def export(
        self, settings: PromptableSegmenterSettings, directory: Path, export_settings: GraphExportSettings
    ) -> PromptableExportManifest:
        """
        Export the graphs of the checkpoint, for Triton as three models of the repository ``directory/model_repository``.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            Checkpoint to export, with ``runtime`` ``PYTORCH``.
        directory : Path
            Directory to write; created when missing.
        export_settings : GraphExportSettings
            ONNX files or a Triton model repository, with the names and serving options of its models.

        Returns
        -------
        PromptableExportManifest
            Manifest written into ``directory``.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``, ``backend`` is not exportable, or a Triton model name is not a valid
            directory name.
        """
        segmenter_class: type[MaskDecoderSegmenter[PretrainedProcessor]] = self._segmenter_class(settings)
        return self._export(
            settings, segmenter_class, directory, export_settings.exporter(directory, settings.weights_path)
        )

    def _segmenter_class(
        self, settings: PromptableSegmenterSettings
    ) -> type[MaskDecoderSegmenter[PretrainedProcessor]]:
        settings.check_exportable()
        if settings.backend not in self.EXPORTABLE_BACKENDS:
            raise ValueError(
                f"{settings.backend} segmenters cannot be exported to ONNX. "
                + f"exportable: {sorted(backend.value for backend in self.EXPORTABLE_BACKENDS)}"
            )
        segmenter_class: type[PromptableSegmenter] = settings.segmenter_class()
        if not MaskDecoderSegmenter.is_class_of(segmenter_class):
            raise TypeError(f"{settings.backend} segmenters have no graphs to export.")
        return segmenter_class

    def _export(
        self,
        settings: PromptableSegmenterSettings,
        segmenter_class: type[MaskDecoderSegmenter[PretrainedProcessor]],
        directory: Path,
        exporter: GraphExporter,
    ) -> PromptableExportManifest:
        modules: MaskDecoderModules = segmenter_class.load_modules(settings.weights_path)
        cpu_settings: PromptableSegmenterSettings = dataclasses.replace(
            settings, device=Device.CPU, precision=Precision.FLOAT32
        )
        segmenter: MaskDecoderSegmenter[PretrainedProcessor] = segmenter_class(
            cpu_settings, modules.to_towers(TorchRuntime(Device.CPU, Precision.FLOAT32))
        )
        encodings: list[EncodedImage] = segmenter.encode_images(
            [Image.new("RGB", size) for size in self.EXAMPLE_IMAGE_SIZES]
        )
        input_size: int = encodings[0].frame.input_size
        image_graph: str = self._export_graph(
            exporter,
            self.IMAGE_ENCODER_ROLE,
            modules.image_encoder,
            {"pixel_values": torch.zeros(len(encodings), 3, input_size, input_size)},
            is_batched=True,
        )
        decoder_inputs: dict[str, torch.Tensor] = self._decoder_example(segmenter, encodings[0])
        single_graph: str = self._export_graph(
            exporter, self.SINGLE_MASK_DECODER_ROLE, modules.single_mask_decoder, decoder_inputs, is_batched=False
        )
        multi_graph: str = self._export_graph(
            exporter, self.MULTI_MASK_DECODER_ROLE, modules.multi_mask_decoder, decoder_inputs, is_batched=False
        )
        segmenter_class.load_processor(settings.weights_path).save_pretrained(str(directory))
        manifest: PromptableExportManifest = PromptableExportManifest(
            backend=settings.backend,
            source_weights_path=settings.weights_path,
            runtime=exporter.runtime,
            image_encoder=image_graph,
            single_mask_decoder=single_graph,
            multi_mask_decoder=multi_graph,
        )
        manifest.write(directory)
        return manifest

    def _decoder_example(
        self, segmenter: MaskDecoderSegmenter[PretrainedProcessor], encoding: EncodedImage
    ) -> dict[str, torch.Tensor]:
        prompts: list[ObjectPrompt] = [
            ObjectPrompt.from_coordinates(positive_points=[positive], negative_points=[negative])
            for positive, negative in self.EXAMPLE_POINTS
        ]
        return segmenter.decoder_inputs(encoding, prompts)

    @staticmethod
    def _export_graph(
        exporter: GraphExporter,
        role: str,
        module: SegmenterGraphModule,
        inputs: dict[str, torch.Tensor],
        *,
        is_batched: bool,
    ) -> str:
        return exporter.export(role, module, inputs, module.output_names, module.dynamic_axes, is_batched=is_batched)
