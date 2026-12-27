from pathlib import Path

from model_downloader import ModelDownloader
from transformers import ProcessorMixin

from ....promptable import PromptableSegmenter, PromptableSegmenterSettings
from ...checkpoint import Checkpoint
from ..parts import MaskDecoderParts
from ..segmenter import MaskDecoderSegmenter
from .manifest import PromptableExportManifest


class PromptableExportLoader:
    """
    Creates the promptable segmenter of an export directory, its models run by ONNX Runtime or by a Triton server.
    """

    @staticmethod
    def load(
        settings: PromptableSegmenterSettings, model_downloader: ModelDownloader | None = None
    ) -> PromptableSegmenter:
        """
        Load the segmenter of an export directory.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            Export directory as ``weights.name``, with the backend and ``execution.runtime`` it was exported for.
        model_downloader : ModelDownloader | None
            Downloader whose use policy is checked for the weights the export was made from; None checks no use.

        Returns
        -------
        PromptableSegmenter
            Segmenter of the exported backend.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If the backend is not exported, or the export was made for another backend or runtime.
        FileNotFoundError
            If ``weights.name`` is not an export directory.
        """
        segmenter_class: type[MaskDecoderSegmenter[ProcessorMixin]] = MaskDecoderSegmenter.class_of(settings.backend)
        directory: Path = Path(settings.weights.name)
        manifest: PromptableExportManifest = PromptableExportManifest.read(directory)
        if manifest.backend is not settings.backend:
            raise ValueError(f"{directory} was exported from a {manifest.backend} checkpoint, not {settings.backend}.")
        checkpoint: Checkpoint = Checkpoint.of_export(
            settings.backend.catalog, settings.weights, manifest.source_weights_path, model_downloader
        )
        return segmenter_class(
            settings=settings,
            weights_name=checkpoint.name,
            license=checkpoint.license,
            processor=segmenter_class.load_processor(checkpoint),
            parts=MaskDecoderParts(**manifest.open_models(settings.execution, directory)),
        )
