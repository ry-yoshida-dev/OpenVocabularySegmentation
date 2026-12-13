from pathlib import Path

from ..backends.memory_tracker import MemoryObjectTracker
from ..backends.memory_tracker.graphs import MemoryTrackerTowers
from ..video.object_tracking import ObjectTrackerSettings
from .tracker_manifest import TrackerExportManifest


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
            Export directory as ``weights_path``, with the ``backend`` and ``runtime`` the export was made for; with
            ``ONNX``, ``onnx_providers`` or else the providers of ``device`` run the graphs, and with ``TRITON``, the
            server at ``triton_url`` does, over ``triton_protocol``. ``device`` and ``precision`` also run the rest of
            the model.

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
        if manifest.runtime is not settings.runtime:
            raise ValueError(
                f"{directory} was exported for runtime {manifest.runtime}, not {settings.runtime}; "
                + "export the checkpoint again for this runtime."
            )
        towers: MemoryTrackerTowers = MemoryTrackerTowers(
            vision=settings.open_graph(directory, manifest.vision),
            single_mask_decoder=settings.open_graph(directory, manifest.single_mask_decoder),
            multi_mask_decoder=settings.open_graph(directory, manifest.multi_mask_decoder),
            memory_attention=settings.open_graph(directory, manifest.memory_attention),
            memory_encoder=settings.open_graph(directory, manifest.memory_encoder),
        )
        return MemoryObjectTracker(settings, towers)
