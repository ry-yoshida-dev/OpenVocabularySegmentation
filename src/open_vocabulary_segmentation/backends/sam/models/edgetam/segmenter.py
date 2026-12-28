from typing import ClassVar

from transformers import EdgeTamModel

from .....backends import PromptableBackend
from .....loading.checkpoint import Checkpoint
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
    def _load_model(cls, checkpoint: Checkpoint) -> Sam2FamilyModel:
        """
        Load the EdgeTAM image model of the checkpoint.

        Parameters
        ----------
        checkpoint : Checkpoint
            Checkpoint to load.

        Returns
        -------
        Sam2FamilyModel
            EdgeTAM image model.
        """
        return checkpoint.load_model(EdgeTamModel)
