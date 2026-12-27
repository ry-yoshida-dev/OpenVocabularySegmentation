from typing import ClassVar

from model_loader.transformers import TransformersLoader
from transformers import Sam3TrackerModel, Sam3TrackerProcessor

from ...options import PromptableBackend
from ..sam2 import Sam2FamilyModel, Sam2FamilyProcessor, Sam2PromptableSegmenter


class Sam3PromptableSegmenter(Sam2PromptableSegmenter):
    """
    Interactive (promptable visual) segmentation of SAM 3, backed by ``transformers.Sam3TrackerModel``.

    The SAM 3 tracker shares the SAM 3 vision backbone and works like SAM 2: the image is stretched over the square
    input, the embedding is multi-scale, and points, boxes and masks prompt one object each. It loads from the same
    checkpoint as SAM 3 concept segmentation (``facebook/sam3``, ``model_type`` ``sam3_video``).
    """

    BACKEND: ClassVar[PromptableBackend] = PromptableBackend.SAM3

    @classmethod
    def load_processor(cls, loader: TransformersLoader) -> Sam2FamilyProcessor:
        return Sam3TrackerProcessor.from_pretrained(**loader.keywords)

    @classmethod
    def _load_model(cls, loader: TransformersLoader) -> Sam2FamilyModel:
        """
        Load the SAM 3 tracker of the checkpoint.

        Parameters
        ----------
        loader : TransformersLoader
            Loader of the checkpoint.

        Returns
        -------
        Sam2FamilyModel
            SAM 3 tracker model.
        """
        return loader.load_model(Sam3TrackerModel)
