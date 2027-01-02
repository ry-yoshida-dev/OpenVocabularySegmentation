from enum import StrEnum

from model_downloader import ModelCatalog


class ObjectTrackerBackend(StrEnum):
    """
    Model family that tracks prompted objects through a video with a memory of past frames.

    Attributes
    ----------
    SAM2 : str
        SAM 2 and SAM 2.1 video predictor through Hugging Face ``transformers`` (``Sam2VideoModel``).
    SAM3 : str
        SAM 3 tracker through Hugging Face ``transformers`` (``Sam3TrackerVideoModel``), and the tracker of SAM 3.1,
        which needs the ``sam31-tracking`` extra and runs with PyTorch only.
    EDGETAM : str
        EdgeTAM video predictor through Hugging Face ``transformers`` (``EdgeTamVideoModel``): SAM 2 with a light
        image encoder and a spatial perceiver over its memory; needs the ``timm`` package.
    """

    SAM2 = "sam2"
    SAM3 = "sam3"
    EDGETAM = "edgetam"

    @property
    def model_types(self) -> frozenset[str]:
        """
        ``model_type`` values of the checkpoints the family loads.

        Returns
        -------
        frozenset[str]
            Accepted ``model_type`` of the checkpoint's ``config.json``.
        """
        match self:
            case ObjectTrackerBackend.SAM2:
                return frozenset({"sam2_video"})
            case ObjectTrackerBackend.SAM3:
                return frozenset({"sam3_video", "sam3_tracker_video"})
            case ObjectTrackerBackend.EDGETAM:
                return frozenset({"edgetam_video"})

    @property
    def catalog(self) -> ModelCatalog:
        """
        Checkpoints of the family that are pinned, verified and licensed, importing its sub-package only.

        Returns
        -------
        ModelCatalog
            Checkpoints found by name or repository id; others load from the Hub or a folder.
        """
        match self:
            case ObjectTrackerBackend.SAM2:
                from ..sam.models.sam2.weights import SAM2_WEIGHTS

                return SAM2_WEIGHTS
            case ObjectTrackerBackend.SAM3:
                from ..sam.models.sam3.weights import SAM3_WEIGHTS

                return SAM3_WEIGHTS
            case ObjectTrackerBackend.EDGETAM:
                from ..sam.models.edgetam.weights import EDGETAM_WEIGHTS

                return EDGETAM_WEIGHTS
