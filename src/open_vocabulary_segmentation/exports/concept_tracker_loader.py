from pathlib import Path

from ..backends.memory_tracker.graphs import MemoryTrackerTowers
from ..backends.sam3 import Sam3ConceptTracker
from ..backends.sam3.graphs import Sam3ConceptTowers, Sam3VideoTowers
from ..video.concept_tracking import ConceptTrackerSettings
from .concept_tracker_manifest import ConceptTrackerExportManifest


class ConceptTrackerExportLoader:
    """
    Creates the SAM 3 video concept tracker of an export directory, its graphs run by ONNX Runtime or by a Triton
    server.
    """

    @staticmethod
    def load(settings: ConceptTrackerSettings) -> Sam3ConceptTracker:
        """
        Load the concept tracker of an export directory.

        Parameters
        ----------
        settings : ConceptTrackerSettings
            Export directory as ``weights_path``, with the ``runtime`` the export was made for; with ``ONNX``,
            ``onnx_providers`` or else the providers of ``device`` run the graphs, and with ``TRITON``, the server at
            ``triton_url`` does, over ``triton_protocol``. ``device`` and ``precision`` also run the rest of the
            model.

        Returns
        -------
        Sam3ConceptTracker
            Concept tracker on the exported graphs.

        Raises
        ------
        ValueError
            If the export was made for another runtime.
        """
        directory: Path = Path(settings.weights_path)
        manifest: ConceptTrackerExportManifest = ConceptTrackerExportManifest.read(directory)
        if manifest.runtime is not settings.runtime:
            raise ValueError(
                f"{directory} was exported for runtime {manifest.runtime}, not {settings.runtime}; "
                + "export the checkpoint again for this runtime."
            )
        towers: Sam3VideoTowers = Sam3VideoTowers(
            concept=Sam3ConceptTowers(
                vision=settings.open_graph(directory, manifest.vision),
                text=settings.open_graph(directory, manifest.text),
                geometry=settings.open_graph(directory, manifest.geometry),
                detector=settings.open_graph(directory, manifest.detector),
            ),
            tracker=MemoryTrackerTowers(
                vision=None,
                single_mask_decoder=settings.open_graph(directory, manifest.single_mask_decoder),
                multi_mask_decoder=settings.open_graph(directory, manifest.multi_mask_decoder),
                memory_attention=settings.open_graph(directory, manifest.memory_attention),
                memory_encoder=settings.open_graph(directory, manifest.memory_encoder),
            ),
        )
        return Sam3ConceptTracker(settings, towers)
