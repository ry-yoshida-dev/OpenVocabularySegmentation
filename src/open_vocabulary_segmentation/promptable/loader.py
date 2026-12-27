from inference_engine import RuntimeKind
from model_downloader import ModelDownloader

from .segmenter import PromptableSegmenter
from .settings import PromptableSegmenterSettings


class PromptableSegmenterLoader:
    """
    Loads the promptable segmenter of its settings: a checkpoint run by PyTorch, or an export run by ONNX Runtime or
    Triton.
    """

    @staticmethod
    def load(
        settings: PromptableSegmenterSettings, model_downloader: ModelDownloader | None = None
    ) -> PromptableSegmenter:
        """
        Load a promptable segmenter, importing the sub-package of its backend only.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            Backend, weights and how the segmenter runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        PromptableSegmenter
            Loaded segmenter.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license of the weights, for an export of those it was made from, does not permit the intended use.
        ValueError
            If the backend does not run with the runtime, the checkpoint has an architecture of another backend, or
            an export was made for another backend or runtime.
        FileNotFoundError
            If the runtime is ``ONNX`` or ``TRITON`` and ``weights.name`` is not an export directory.
        """
        match settings.execution.runtime:
            case RuntimeKind.PYTORCH:
                from ..backends.checkpoint import Checkpoint

                checkpoint: Checkpoint = Checkpoint.locate(settings.backend.catalog, settings.weights, model_downloader)
                return settings.backend.segmenter_class.from_checkpoint(settings, checkpoint)
            case RuntimeKind.ONNX | RuntimeKind.TRITON:
                from ..backends.mask_decoder.export import PromptableExportLoader

                return PromptableExportLoader.load(settings, model_downloader)
