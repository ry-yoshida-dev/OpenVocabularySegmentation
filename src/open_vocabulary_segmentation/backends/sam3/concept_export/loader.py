from pathlib import Path

from ....settings import SegmenterSettings
from ..graphs import Sam3ConceptTowers
from ..segmenter import Sam3Segmenter
from .manifest import ConceptExportManifest


class ConceptExportLoader:
    """
    Creates the SAM 3 concept segmenter of an export directory, its graphs run by ONNX Runtime or by a Triton server.
    """

    @staticmethod
    def load(settings: SegmenterSettings) -> Sam3Segmenter:
        """
        Load the segmenter of an export directory.

        Parameters
        ----------
        settings : SegmenterSettings
            Export directory as ``weights_path``, with the ``execution.runtime`` the export was made for; with ``ONNX``,
            the accelerator of ``onnx_runtime`` runs the graphs on ``device``, and with ``TRITON``, the server at
            ``triton_url`` does, over ``triton_protocol``.

        Returns
        -------
        Sam3Segmenter
            Segmenter on the exported graphs.

        Raises
        ------
        ValueError
            If the export was made for another runtime.
        """
        directory: Path = Path(settings.weights_path)
        manifest: ConceptExportManifest = ConceptExportManifest.read(directory)
        manifest.check_runtime(settings.execution.runtime, directory)
        towers: Sam3ConceptTowers = Sam3ConceptTowers(
            vision=settings.execution.open_model(directory, manifest.vision),
            text=settings.execution.open_model(directory, manifest.text),
            geometry=settings.execution.open_model(directory, manifest.geometry),
            detector=settings.execution.open_model(directory, manifest.detector),
        )
        return Sam3Segmenter(settings, towers)
