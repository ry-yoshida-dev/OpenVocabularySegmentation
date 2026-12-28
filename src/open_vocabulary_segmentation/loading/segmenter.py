from inference_engine import RuntimeKind
from model_downloader import ModelDownloader
from open_vocabulary_detector import DetectorSettings, OpenVocabularyDetector, load_detector

from ..backends import SegmenterBackend
from ..backends.promptable_segmenter import PromptableSegmenter
from ..backends.segmenter import OpenVocabularySegmenter
from ..settings import PromptableSegmenterSettings, SegmenterSettings
from .promptable_segmenter import load_promptable_segmenter


def load_segmenter(
    settings: SegmenterSettings, model_downloader: ModelDownloader | None = None
) -> OpenVocabularySegmenter:
    """
    Load the segmenter of its settings: a checkpoint run by PyTorch, or an export run by ONNX Runtime or Triton.

    Only the sub-package of its backend is imported. A box-prompted backend also loads its box detector and the
    promptable segmenter masking the boxes.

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
            return _load_box_prompted(settings, box_detector, model_downloader)
        case SegmenterBackend.SAM3:
            if is_pytorch:
                from ..backends.sam.models.sam3 import Sam3Segmenter
                from ..backends.sam.models.sam3.weights import SAM3_WEIGHTS
                from .checkpoint import Checkpoint

                return Sam3Segmenter.from_checkpoint(
                    settings, Checkpoint.locate(SAM3_WEIGHTS, settings.weights, model_downloader)
                )
            from ..backends.sam.models.sam3.concept_export import ConceptExportLoader

            return ConceptExportLoader.load(settings, model_downloader)
        case SegmenterBackend.FLORENCE2 | SegmenterBackend.FLORENCE2_REFERRING:
            from open_vocabulary_detector.backends.florence2.weights import FLORENCE2_WEIGHTS

            from ..backends.florence2 import Florence2Engine, Florence2ReferringSegmenter, Florence2Segmenter
            from .checkpoint import Checkpoint

            checkpoint: Checkpoint = Checkpoint.locate(FLORENCE2_WEIGHTS, settings.weights, model_downloader)
            engine: Florence2Engine = Florence2Engine.from_checkpoint(checkpoint, settings.execution)
            if settings.backend is SegmenterBackend.FLORENCE2:
                return Florence2Segmenter(settings=settings, license=checkpoint.license, engine=engine)
            return Florence2ReferringSegmenter(settings=settings, license=checkpoint.license, engine=engine)


def _load_box_prompted(
    settings: SegmenterSettings, box_detector_settings: DetectorSettings, model_downloader: ModelDownloader | None
) -> OpenVocabularySegmenter:
    from ..backends.box_prompted import BoxPromptedSegmenter

    mask_settings: PromptableSegmenterSettings = settings.promptable_settings()
    box_detector: OpenVocabularyDetector
    mask_segmenter: PromptableSegmenter
    if settings.execution.runtime is RuntimeKind.PYTORCH:
        # Loading the detector checks its own use: both are checked before either is downloaded.
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        downloader.check_use(mask_settings.backend.catalog, mask_settings.weights)
        box_detector = load_detector(box_detector_settings, model_downloader)
        mask_segmenter = load_promptable_segmenter(mask_settings, model_downloader)
    else:
        # An export is already on this machine, so a wrong one is found before the detector is downloaded.
        mask_segmenter = load_promptable_segmenter(mask_settings, model_downloader)
        box_detector = load_detector(box_detector_settings, model_downloader)
    return BoxPromptedSegmenter(settings=settings, box_detector=box_detector, mask_segmenter=mask_segmenter)
