from pathlib import Path

from inference_engine import ExportedGraphOptions

from ..backends.mask_decoder import MaskDecoderSegmenter, MaskDecoderTowers
from ..promptable import PromptableSegmenter, PromptableSegmenterSettings
from .manifest import PromptableExportManifest


class PromptableExportLoader:
    """
    Creates the promptable segmenter of an export directory, its graphs run by ONNX Runtime or by a Triton server.
    """

    @staticmethod
    def load(settings: PromptableSegmenterSettings) -> PromptableSegmenter:
        """
        Load the segmenter of an export directory.

        Parameters
        ----------
        settings : PromptableSegmenterSettings
            Export directory as ``weights_path``, with the backend and ``runtime`` it was exported for; with ``ONNX``,
            ``onnx_providers`` or else the providers of ``device`` run the graphs, and with ``TRITON``, the server
            at ``triton_url`` does, over ``triton_protocol``.

        Returns
        -------
        PromptableSegmenter
            Segmenter of the exported backend.

        Raises
        ------
        ValueError
            If the export was made for another backend or runtime.
        TypeError
            If the backend is not a SAM-family backend.
        """
        directory: Path = Path(settings.weights_path)
        manifest: PromptableExportManifest = PromptableExportManifest.read(directory)
        if manifest.backend is not settings.backend:
            raise ValueError(f"{directory} was exported from a {manifest.backend} checkpoint, not {settings.backend}.")
        if manifest.runtime is not settings.runtime:
            raise ValueError(
                f"{directory} was exported for runtime {manifest.runtime}, not {settings.runtime}; "
                + "export the checkpoint again for this runtime."
            )
        segmenter_class: type[PromptableSegmenter] = settings.segmenter_class()
        if not MaskDecoderSegmenter.is_class_of(segmenter_class):
            raise TypeError(f"{settings.backend} segmenters do not run exported graphs.")
        options: ExportedGraphOptions = settings.graph_options
        towers: MaskDecoderTowers = MaskDecoderTowers(
            image_encoder=options.open(settings.runtime, settings.device, directory, manifest.image_encoder),
            single_mask_decoder=options.open(
                settings.runtime, settings.device, directory, manifest.single_mask_decoder
            ),
            multi_mask_decoder=options.open(settings.runtime, settings.device, directory, manifest.multi_mask_decoder),
        )
        return segmenter_class(settings, towers, manifest.source_weights_path)
