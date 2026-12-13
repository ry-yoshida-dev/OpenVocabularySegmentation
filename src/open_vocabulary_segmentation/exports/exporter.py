import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import (
    Device,
    GraphDestination,
    GraphExportTarget,
    OnnxExporter,
    OnnxFileTarget,
    Precision,
    RuntimeKind,
    TorchRuntime,
    TritonModelConfig,
    TritonModelRepository,
    TritonRepositoryTarget,
)
from PIL import Image

from ..backends.mask_decoder import MaskDecoderModules, MaskDecoderSegmenter, PretrainedProcessor, SegmenterGraphModule
from ..object_prompt import ObjectPrompt
from ..options import PromptableBackend
from ..promptable import EncodedImage, PromptableSegmenter, PromptableSegmenterSettings
from .manifest import PromptableExportManifest


@dataclass(frozen=True)
class PromptableSegmenterOnnxExporter:
    """
    Exports the image encoder and the one-mask and three-mask decoders of a SAM-family checkpoint to ONNX, as files
    for ONNX Runtime or as a Triton model repository.

    The graphs are the modules PyTorch runs: the image encoder is traced on a mini-batch of two images with a dynamic
    batch size, the decoders on two prompts of two points each with dynamic prompt and token counts, built by the
    segmenter itself. The processor and a ``PromptableExportManifest`` are saved in the export directory, which the
    client keeps in either case. Florence-2 generates text and is not exported.

    Attributes
    ----------
    exporter : OnnxExporter
        ONNX export options.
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

    exporter: OnnxExporter = field(default_factory=OnnxExporter)

    def export(self, settings: PromptableSegmenterSettings, directory: Path) -> PromptableExportManifest:
        """
        Export the graphs as ONNX files of a directory.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            Checkpoint to export, with ``runtime`` ``PYTORCH``.
        directory : Path
            Directory to write; created when missing.

        Returns
        -------
        PromptableExportManifest
            Manifest written into ``directory``.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH`` or ``backend`` is not exportable.
        """
        segmenter_class: type[MaskDecoderSegmenter[PretrainedProcessor]] = self._segmenter_class(settings)
        target: OnnxFileTarget = OnnxFileTarget(directory)
        return self._export(settings, segmenter_class, directory, target, target)

    def export_triton(
        self,
        settings: PromptableSegmenterSettings,
        directory: Path,
        model_name_prefix: str | None = None,
        config: TritonModelConfig | None = None,
    ) -> PromptableExportManifest:
        """
        Export the graphs as three models of a Triton model repository in ``directory/model_repository``.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            Checkpoint to export, with ``runtime`` ``PYTORCH``.
        directory : Path
            Directory to write; created when missing.
        model_name_prefix : str | None
            Prefix of the model names; None takes the last component of ``weights_path``.
        config : TritonModelConfig | None
            Serving options of the models; the decoders always get ``max_batch_size`` 0, since their first axis is
            not a batch of requests. None runs every request as sent with ONNX Runtime.

        Returns
        -------
        PromptableExportManifest
            Manifest written into ``directory``.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``, ``backend`` is not exportable, or a model name is not a valid
            directory name.
        """
        segmenter_class: type[MaskDecoderSegmenter[PretrainedProcessor]] = self._segmenter_class(settings)
        repository: TritonModelRepository = TritonModelRepository(
            directory / PromptableExportManifest.TRITON_REPOSITORY_DIRECTORY
        )
        prefix: str = Path(settings.weights_path).name if model_name_prefix is None else model_name_prefix
        encoder_config: TritonModelConfig = TritonModelConfig() if config is None else config
        return self._export(
            settings,
            segmenter_class,
            directory,
            TritonRepositoryTarget(repository, prefix, encoder_config),
            TritonRepositoryTarget(repository, prefix, dataclasses.replace(encoder_config, max_batch_size=0)),
        )

    def _segmenter_class(
        self, settings: PromptableSegmenterSettings
    ) -> type[MaskDecoderSegmenter[PretrainedProcessor]]:
        if settings.runtime is not RuntimeKind.PYTORCH:
            raise ValueError(f"export from a checkpoint with runtime {RuntimeKind.PYTORCH}. got {settings.runtime}")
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
        encoder_target: GraphExportTarget,
        decoder_target: GraphExportTarget,
    ) -> PromptableExportManifest:
        image_graph: GraphDestination = encoder_target.destination(self.IMAGE_ENCODER_ROLE)
        single_graph: GraphDestination = decoder_target.destination(self.SINGLE_MASK_DECODER_ROLE)
        multi_graph: GraphDestination = decoder_target.destination(self.MULTI_MASK_DECODER_ROLE)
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
        self._export_graph(
            modules.image_encoder,
            {"pixel_values": torch.zeros(len(encodings), 3, input_size, input_size)},
            image_graph.path,
        )
        decoder_inputs: dict[str, torch.Tensor] = self._decoder_example(segmenter, encodings[0])
        self._export_graph(modules.single_mask_decoder, decoder_inputs, single_graph.path)
        self._export_graph(modules.multi_mask_decoder, decoder_inputs, multi_graph.path)
        segmenter_class.load_processor(settings.weights_path).save_pretrained(str(directory))
        manifest: PromptableExportManifest = PromptableExportManifest(
            backend=settings.backend,
            source_weights_path=settings.weights_path,
            runtime=encoder_target.runtime,
            image_encoder=image_graph.name,
            single_mask_decoder=single_graph.name,
            multi_mask_decoder=multi_graph.name,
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
        return {name: torch.from_numpy(values) for name, values in segmenter.decoder_inputs(encoding, prompts).items()}

    def _export_graph(self, module: SegmenterGraphModule, inputs: dict[str, torch.Tensor], path: Path) -> None:
        self.exporter.export(module.eval(), inputs, module.output_names, module.dynamic_axes, path)
