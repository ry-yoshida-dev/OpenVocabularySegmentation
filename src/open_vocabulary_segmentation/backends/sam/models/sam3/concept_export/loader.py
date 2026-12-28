from pathlib import Path

from inference_engine import ModelRuntime
from model_downloader import ModelDownloader
from transformers import Sam3Processor

from ......loading.checkpoint import Checkpoint
from ......settings import SegmenterSettings
from ..parts import Sam3ConceptParts
from ..segmenter import Sam3Segmenter
from ..weights import SAM3_WEIGHTS
from .models import ExportedConceptModels


class ConceptExportLoader:
    """
    Creates the SAM 3 concept segmenter of an export directory, its parts run by ONNX Runtime or by a Triton server.
    """

    @staticmethod
    def load(settings: SegmenterSettings, model_downloader: ModelDownloader | None = None) -> Sam3Segmenter:
        """
        Load the segmenter of an export directory.

        Parameters
        ----------
        settings : SegmenterSettings
            Export directory as ``weights.name``, with the ``execution.runtime`` the export was made for.
        model_downloader : ModelDownloader | None
            Downloader whose use policy is checked for the weights the export was made from; None checks no use.

        Returns
        -------
        Sam3Segmenter
            Segmenter on the exported parts.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If the export was made for another runtime.
        """
        directory: Path = Path(settings.weights.name)
        exported_models: ExportedConceptModels = ExportedConceptModels.read(directory)
        parts: Sam3ConceptParts[ModelRuntime] = Sam3ConceptParts(
            **exported_models.open_models(settings.execution, directory)
        )
        checkpoint: Checkpoint = Checkpoint.of_export(
            SAM3_WEIGHTS, settings.weights, exported_models.source_weights_path, model_downloader
        )
        return Sam3Segmenter(
            settings=settings,
            license=checkpoint.license,
            processor=checkpoint.load_processor(Sam3Processor),
            parts=parts,
        )
