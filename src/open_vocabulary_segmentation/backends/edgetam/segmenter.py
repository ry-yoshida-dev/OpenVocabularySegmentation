from typing import ClassVar

from model_loader.transformers import TransformersLoader
from transformers import EdgeTamModel

from ...options import PromptableBackend
from ..sam2 import Sam2FamilyModel, Sam2PromptableSegmenter


class EdgeTamPromptableSegmenter(Sam2PromptableSegmenter):
    """
    EdgeTAM backed by ``transformers.EdgeTamModel``.

    EdgeTAM is SAM 2 with a RepViT image encoder (``timm``) small enough for on-device use; its processor, multi-scale
    embedding and mask decoder are those of SAM 2. The published checkpoint is a video checkpoint (``edgetam_video``)
    whose image part is loaded.
    """

    BACKEND: ClassVar[PromptableBackend] = PromptableBackend.EDGETAM

    @classmethod
    def _load_model(cls, loader: TransformersLoader) -> Sam2FamilyModel:
        """
        Load the EdgeTAM image model of the checkpoint.

        Parameters
        ----------
        loader : TransformersLoader
            Loader of the checkpoint.

        Returns
        -------
        Sam2FamilyModel
            EdgeTAM image model.
        """
        return loader.load_model(EdgeTamModel)
