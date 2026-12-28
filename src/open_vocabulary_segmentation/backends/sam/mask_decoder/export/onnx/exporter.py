from pathlib import Path

from inference_engine import Device, OnnxExportSettings, Precision, TorchDevicePlacement
from model_downloader import ModelDownloader
from transformers import ProcessorMixin

from ......loading.checkpoint import Checkpoint
from ......settings import PromptableSegmenterSettings
from ....parts import SegmenterModule
from ...parts import MaskDecoderParts
from ...segmenter import MaskDecoderSegmenter
from ..models import ExportedPromptableModels
from .source import PromptableOnnxSource


class PromptableSegmenterOnnxExporter:
    """
    Exports the image encoder and mask decoders of a SAM-family checkpoint to ONNX (``PromptableOnnxSource``), for ONNX
    Runtime or a Triton server.

    The settings then load the export with the directory as ``weights.name`` and its ``execution.runtime``. Florence-2
    generates text and is not exported.
    """

    def export(
        self,
        settings: PromptableSegmenterSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ExportedPromptableModels:
        """
        Export the checkpoint of ``settings``, which needs the ``onnx`` extra.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            Checkpoint to export; the exported models are float32 whatever ``execution``.
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        export_settings : OnnxExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ExportedPromptableModels
            Exported models, as recorded in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If ``execution.runtime`` is not ``PYTORCH``, ``backend`` is not exported, or the Triton model names are not
            valid directory names.
        """
        settings.execution.check_exportable()
        segmenter_class: type[MaskDecoderSegmenter[ProcessorMixin]] = MaskDecoderSegmenter.class_of(settings.backend)
        checkpoint: Checkpoint = Checkpoint.locate(settings.backend.catalog, settings.weights, model_downloader)
        modules: MaskDecoderParts[SegmenterModule] = segmenter_class.load_modules(checkpoint)
        source: PromptableOnnxSource = PromptableOnnxSource(
            segmenter=segmenter_class(
                settings=settings,
                weights_name=checkpoint.name,
                license=checkpoint.license,
                processor=segmenter_class.load_processor(checkpoint),
                parts=modules.to_runtime(TorchDevicePlacement(Device.CPU, Precision.FLOAT32)),
            ),
            modules=modules,
        )
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        return targets.exporter(directory, settings.weights.name).export_checkpoint(source)
