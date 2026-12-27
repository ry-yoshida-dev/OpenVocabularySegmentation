from pathlib import Path

from ....video.concept_tracking import ConceptTrackerSettings
from ...memory_tracker.graphs import MemoryTrackerTowers
from ..concept_tracker import Sam3ConceptTracker
from ..graphs import Sam3ConceptTowers, Sam3VideoTowers
from .manifest import ConceptTrackerExportManifest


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
            Export directory as ``weights_path``, with the ``execution.runtime`` the export was made for; with ``ONNX``,
            the accelerator of ``onnx_runtime`` runs the graphs on ``device``, and with ``TRITON``, the server at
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
        manifest.check_runtime(settings.execution.runtime, directory)
        towers: Sam3VideoTowers = Sam3VideoTowers(
            concept=Sam3ConceptTowers(
                vision=settings.execution.open_model(directory, manifest.vision),
                text=settings.execution.open_model(directory, manifest.text),
                geometry=settings.execution.open_model(directory, manifest.geometry),
                detector=settings.execution.open_model(directory, manifest.detector),
            ),
            tracker=MemoryTrackerTowers(
                vision=None,
                single_mask_decoder=settings.execution.open_model(directory, manifest.single_mask_decoder),
                multi_mask_decoder=settings.execution.open_model(directory, manifest.multi_mask_decoder),
                memory_attention=settings.execution.open_model(directory, manifest.memory_attention),
                memory_encoder=settings.execution.open_model(directory, manifest.memory_encoder),
            ),
        )
        return Sam3ConceptTracker(settings, towers)
