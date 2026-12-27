from pathlib import Path

from ....promptable import PromptableSegmenter, PromptableSegmenterSettings
from ..segmenter import MaskDecoderSegmenter
from ..towers import MaskDecoderTowers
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
            Export directory as ``weights_path``, with the backend and ``execution.runtime`` it was exported for; with
            ``ONNX``, the accelerator of ``onnx_runtime`` runs the graphs on ``device``, and with ``TRITON``, the server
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
        manifest.check_runtime(settings.execution.runtime, directory)
        segmenter_class: type[PromptableSegmenter] = settings.segmenter_class()
        if not MaskDecoderSegmenter.is_class_of(segmenter_class):
            raise TypeError(f"{settings.backend} segmenters do not run exported graphs.")
        towers: MaskDecoderTowers = MaskDecoderTowers(
            image_encoder=settings.execution.open_model(directory, manifest.image_encoder),
            single_mask_decoder=settings.execution.open_model(directory, manifest.single_mask_decoder),
            multi_mask_decoder=settings.execution.open_model(directory, manifest.multi_mask_decoder),
        )
        return segmenter_class(settings, towers, manifest.source_weights_path)
