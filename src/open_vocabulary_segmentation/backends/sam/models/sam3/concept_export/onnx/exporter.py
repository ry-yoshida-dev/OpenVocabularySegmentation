from pathlib import Path
from typing import ClassVar

from inference_engine import OnnxExportSettings
from model_downloader import ModelDownloader
from transformers import Sam3Processor

from .......backends import SegmenterBackend
from .......loading.checkpoint import Checkpoint
from .......settings import SegmenterSettings
from ...segmenter import Sam3Segmenter
from ...weights import SAM3_WEIGHTS
from ..models import ExportedConceptModels
from .source import ConceptOnnxSource


class Sam3ConceptOnnxExporter:
    """
    Exports the vision, text and geometry encoders and the detector of SAM 3 concept segmentation to ONNX
    (``ConceptOnnxSource``), for ONNX Runtime or a Triton server.

    The settings then load the export with the directory as ``weights.name`` and its ``execution.runtime``. Eager
    attention is loaded, since the decomposition of scaled dot-product attention fails to trace the detector.
    Box-prompted backends have no models of their own: ``PromptableSegmenterOnnxExporter`` exports their
    ``promptable_settings()``.
    """

    ATTENTION_IMPLEMENTATION: ClassVar[str] = "eager"

    def export(
        self,
        settings: SegmenterSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ExportedConceptModels:
        """
        Export the checkpoint of ``settings``, which needs the ``onnx`` extra.

        Parameters
        ----------
        settings : SegmenterSettings
            SAM 3 checkpoint to export; the exported models are float32 whatever ``execution``.
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        export_settings : OnnxExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ExportedConceptModels
            Exported models, as recorded in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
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
        checkpoint: Checkpoint = Checkpoint.locate(SAM3_WEIGHTS, settings.weights, model_downloader)
        source: ConceptOnnxSource = ConceptOnnxSource(
            source_weights_path=settings.weights.name,
            modules=Sam3Segmenter.load_modules(checkpoint, self.ATTENTION_IMPLEMENTATION),
            processor=checkpoint.load_processor(Sam3Processor),
        )
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        return targets.exporter(directory, settings.weights.name).export_checkpoint(source)
