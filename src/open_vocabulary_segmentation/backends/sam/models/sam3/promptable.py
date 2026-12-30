from typing import ClassVar

from transformers import Sam3TrackerModel, Sam3TrackerProcessor

from .....backends import PromptableBackend
from .....loading.checkpoint import Checkpoint
from ..sam2 import Sam2FamilyModel, Sam2FamilyProcessor, Sam2PromptableSegmenter
from .multiplex_checkpoint import MultiplexCheckpoint


class Sam3PromptableSegmenter(Sam2PromptableSegmenter):
    """
    Interactive (promptable visual) segmentation of SAM 3, backed by ``transformers.Sam3TrackerModel``.

    The SAM 3 tracker shares the SAM 3 vision backbone and works like SAM 2: the image is stretched over the square
    input, the embedding is multi-scale, and points, boxes and masks prompt one object each. It loads from the same
    checkpoint as SAM 3 concept segmentation (``facebook/sam3``, ``model_type`` ``sam3_video``). SAM 3.1 has the same
    model with a feature pyramid and heads of its own (``MultiplexCheckpoint``).
    """

    BACKEND: ClassVar[PromptableBackend] = PromptableBackend.SAM3

    @classmethod
    def load_processor(cls, checkpoint: Checkpoint) -> Sam2FamilyProcessor:
        return checkpoint.load_processor(Sam3TrackerProcessor)

    @classmethod
    def _load_model(cls, checkpoint: Checkpoint) -> Sam2FamilyModel:
        """
        Load the SAM 3 tracker of the checkpoint.

        Parameters
        ----------
        checkpoint : Checkpoint
            Checkpoint to load.

        Returns
        -------
        Sam2FamilyModel
            SAM 3 tracker model.
        """
        if MultiplexCheckpoint.is_present_in(checkpoint):
            return MultiplexCheckpoint(checkpoint).load_promptable_model()
        return checkpoint.load_model(Sam3TrackerModel)
