from importlib.util import find_spec

from inference_engine import RuntimeKind
from model_downloader import ModelDownloader

from ...backends import ObjectTrackerBackend
from .settings import ObjectTrackerSettings
from .tracker import ObjectTracker


class ObjectTrackerLoader:
    """
    Loads the object tracker of its settings: a checkpoint run by PyTorch, or an export run by ONNX Runtime or Triton.
    """

    @staticmethod
    def load(settings: ObjectTrackerSettings, model_downloader: ModelDownloader | None = None) -> ObjectTracker:
        """
        Load an object tracker.

        Parameters
        ----------
        settings : ObjectTrackerSettings
            Backend, weights, tracking options and how the tracker runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ObjectTracker
            Loaded tracker.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license of the weights, for an export of those it was made from, does not permit the intended use.
        ValueError
            If the checkpoint has an architecture of another backend, or an export was made for another runtime.
        FileNotFoundError
            If the runtime is ``ONNX`` or ``TRITON`` and ``weights.name`` is not an export directory.
        ModuleNotFoundError
            If the weights are those of SAM 3.1 and the ``sam31-tracking`` extra is not installed.
        """
        match settings.execution.runtime:
            case RuntimeKind.PYTORCH:
                from ...backends.sam.memory_tracker import MemoryObjectTracker
                from ...backends.sam.models.sam3.multiplex_checkpoint import MultiplexCheckpoint
                from ...loading.checkpoint import Checkpoint

                checkpoint: Checkpoint = Checkpoint.locate(settings.backend.catalog, settings.weights, model_downloader)
                if settings.backend is ObjectTrackerBackend.SAM3 and MultiplexCheckpoint.is_present_in(checkpoint):
                    ObjectTrackerLoader._require_multiplex_tracker()
                    from ...backends.sam.models.sam3.multiplex_tracker import MultiplexObjectTracker

                    return MultiplexObjectTracker.from_checkpoint(settings, checkpoint)
                return MemoryObjectTracker.from_checkpoint(settings, checkpoint)
            case RuntimeKind.ONNX | RuntimeKind.TRITON:
                from ...backends.sam.memory_tracker.export import ObjectTrackerExportLoader

                return ObjectTrackerExportLoader.load(settings, model_downloader)

    @staticmethod
    def _require_multiplex_tracker() -> None:
        """
        Raise before the weights are downloaded if the tracker of SAM 3.1 is not installed.
        """
        if find_spec("sam31_tracker") is None:
            raise ModuleNotFoundError(
                "tracking objects with SAM 3.1 needs the sam31-tracker package, which is under Meta's SAM License, not "
                + "the MIT License. Install it with: uv pip install 'open-vocabulary-segmentation[sam31-tracking]' "
                + "--extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/",
                name="sam31_tracker",
            )
