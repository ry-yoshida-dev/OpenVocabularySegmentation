from inference_engine import RuntimeKind
from model_downloader import ModelDownloader
from open_vocabulary_detector import DetectorLoader, DetectorSettings

from .backends import SegmenterBackend
from .promptable import PromptableSegmenterLoader
from .segmenter import OpenVocabularySegmenter
from .settings import SegmenterSettings


class SegmenterLoader:
    """
    Loads the segmenter of its settings: a checkpoint run by PyTorch, or an export run by ONNX Runtime or Triton.
    """

    @staticmethod
    def load(settings: SegmenterSettings, model_downloader: ModelDownloader | None = None) -> OpenVocabularySegmenter:
        """
        Load a segmenter, importing the sub-package of its backend only.

        A box-prompted backend also loads its box detector and the promptable segmenter masking the boxes.

        Parameters
        ----------
        settings : SegmenterSettings
            Backend, weights, thresholds, box detector and how the segmenter runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        OpenVocabularySegmenter
            Loaded segmenter.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license of the weights, for an export of those it was made from, does not permit the intended use.
        ValueError
            If ``box_detector`` is missing for a box-prompted backend or given for another one, or the backend does
            not run with the runtime, before anything is downloaded; or if the checkpoint has an architecture of
            another backend, or an export was made for another backend or runtime.
        FileNotFoundError
            If the runtime is ``ONNX`` or ``TRITON`` and ``weights.name`` is not an export directory.
        """
        box_detector: DetectorSettings | None = settings.box_detector
        is_pytorch: bool = settings.execution.runtime is RuntimeKind.PYTORCH
        if box_detector is not None and not settings.backend.is_box_prompted:
            raise ValueError(f"{settings.backend} finds instances itself and takes no box_detector settings.")
        if not is_pytorch and not settings.backend.is_exported:
            raise ValueError(f"{settings.backend} is not exported and runs with {RuntimeKind.PYTORCH} only.")
        match settings.backend:
            case SegmenterBackend.SAM | SegmenterBackend.SAM2 | SegmenterBackend.EDGETAM:
                if box_detector is None:
                    raise ValueError(f"{settings.backend} masks detected boxes and needs box_detector settings.")
                from .backends.box_prompted import BoxPromptedSegmenter

                return BoxPromptedSegmenter(
                    settings=settings,
                    box_detector=DetectorLoader.load(box_detector, model_downloader),
                    mask_segmenter=PromptableSegmenterLoader.load(settings.promptable_settings(), model_downloader),
                )
            case SegmenterBackend.SAM3:
                if is_pytorch:
                    from .backends.checkpoint import Checkpoint
                    from .backends.sam3 import Sam3Segmenter
                    from .backends.sam3.weights import SAM3_WEIGHTS

                    return Sam3Segmenter.from_checkpoint(
                        settings, Checkpoint.locate(SAM3_WEIGHTS, settings.weights, model_downloader)
                    )
                from .backends.sam3.concept_export import ConceptExportLoader

                return ConceptExportLoader.load(settings, model_downloader)
            case SegmenterBackend.FLORENCE2 | SegmenterBackend.FLORENCE2_REFERRING:
                from open_vocabulary_detector.backends.florence2.weights import FLORENCE2_WEIGHTS

                from .backends.checkpoint import Checkpoint
                from .backends.florence2 import Florence2Engine, Florence2ReferringSegmenter, Florence2Segmenter

                checkpoint: Checkpoint = Checkpoint.locate(FLORENCE2_WEIGHTS, settings.weights, model_downloader)
                engine: Florence2Engine = Florence2Engine.from_checkpoint(checkpoint, settings.execution)
                if settings.backend is SegmenterBackend.FLORENCE2:
                    return Florence2Segmenter(settings=settings, license=checkpoint.license, engine=engine)
                return Florence2ReferringSegmenter(settings=settings, license=checkpoint.license, engine=engine)
