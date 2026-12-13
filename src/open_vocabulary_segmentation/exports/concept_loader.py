from pathlib import Path

from ..backends.sam3 import Sam3Segmenter
from ..backends.sam3.graphs import Sam3ConceptTowers
from ..settings import SegmenterSettings
from .concept_manifest import ConceptExportManifest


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
            Export directory as ``weights_path``, with ``runtime`` the export was made for; with ``ONNX``,
            ``onnx_providers`` or else the providers of ``device`` run the graphs, and with ``TRITON``, the server at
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
        if manifest.runtime is not settings.runtime:
            raise ValueError(
                f"{directory} was exported for runtime {manifest.runtime}, not {settings.runtime}; "
                + "export the checkpoint again for this runtime."
            )
        towers: Sam3ConceptTowers = Sam3ConceptTowers(
            vision=settings.open_graph(directory, manifest.vision),
            text=settings.open_graph(directory, manifest.text),
            geometry=settings.open_graph(directory, manifest.geometry),
            detector=settings.open_graph(directory, manifest.detector),
        )
        return Sam3Segmenter(settings, towers)
