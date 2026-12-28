from inference_engine import RuntimeKind
from model_downloader import ModelDownloader

from .settings import ConceptTrackerSettings
from .tracker import ConceptTracker


class ConceptTrackerLoader:
    """
    Loads the concept tracker of its settings: a checkpoint run by PyTorch, or an export run by ONNX Runtime or
    Triton.
    """

    @staticmethod
    def load(settings: ConceptTrackerSettings, model_downloader: ModelDownloader | None = None) -> ConceptTracker:
        """
        Load a concept tracker.

        Parameters
        ----------
        settings : ConceptTrackerSettings
            Weights, thresholds, tracking options and how the tracker runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ConceptTracker
            Loaded tracker.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license of the weights, for an export of those it was made from, does not permit the intended use.
        ValueError
            If the checkpoint is not a SAM 3 video checkpoint, or an export was made for another runtime.
        FileNotFoundError
            If the runtime is ``ONNX`` or ``TRITON`` and ``weights.name`` is not an export directory.
        """
        match settings.execution.runtime:
            case RuntimeKind.PYTORCH:
                from ...backends.sam.models.sam3 import Sam3ConceptTracker
                from ...backends.sam.models.sam3.weights import SAM3_WEIGHTS
                from ...loading.checkpoint import Checkpoint

                return Sam3ConceptTracker.from_checkpoint(
                    settings, Checkpoint.locate(SAM3_WEIGHTS, settings.weights, model_downloader)
                )
            case RuntimeKind.ONNX | RuntimeKind.TRITON:
                from ...backends.sam.models.sam3.concept_tracker_export import ConceptTrackerExportLoader

                return ConceptTrackerExportLoader.load(settings, model_downloader)
