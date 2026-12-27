from pathlib import Path

from ....video.object_tracking import ObjectTrackerSettings
from ..graphs import MemoryTrackerTowers
from ..tracker import MemoryObjectTracker
from .manifest import TrackerExportManifest


class TrackerExportLoader:
    """
    Creates the video tracker of an export directory, its graphs run by ONNX Runtime or by a Triton server.
    """

    @staticmethod
    def load(settings: ObjectTrackerSettings) -> MemoryObjectTracker:
        """
        Load the tracker of an export directory.

        Parameters
        ----------
        settings : ObjectTrackerSettings
            Export directory as ``weights_path``, with the ``backend`` and ``execution.runtime`` the export was made
            for; with ``ONNX``, the accelerator of ``onnx_runtime`` runs the graphs on ``device``, and with ``TRITON``,
            the server at ``triton_url`` does, over ``triton_protocol``. ``device`` and ``precision`` also run the rest
            of the model.

        Returns
        -------
        MemoryObjectTracker
            Tracker on the exported graphs.

        Raises
        ------
        ValueError
            If the export was made for another runtime or another backend.
        """
        directory: Path = Path(settings.weights_path)
        manifest: TrackerExportManifest = TrackerExportManifest.read(directory)
        manifest.check_runtime(settings.execution.runtime, directory)
        towers: MemoryTrackerTowers = MemoryTrackerTowers(
            vision=settings.execution.open_model(directory, manifest.vision),
            single_mask_decoder=settings.execution.open_model(directory, manifest.single_mask_decoder),
            multi_mask_decoder=settings.execution.open_model(directory, manifest.multi_mask_decoder),
            memory_attention=settings.execution.open_model(directory, manifest.memory_attention),
            memory_encoder=settings.execution.open_model(directory, manifest.memory_encoder),
        )
        return MemoryObjectTracker(settings, towers)
