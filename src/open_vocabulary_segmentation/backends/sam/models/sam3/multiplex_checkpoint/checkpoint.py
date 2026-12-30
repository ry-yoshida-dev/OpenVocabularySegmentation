from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import ClassVar, cast

import torch
from transformers import (
    PreTrainedModel,
    Sam3Config,
    Sam3Model,
    Sam3TrackerModel,
    Sam3TrackerVideoConfig,
    Sam3VideoConfig,
    Sam3VisionConfig,
)

from ......loading.checkpoint import Checkpoint
from .tensor_converter import TensorConverter


@dataclass(frozen=True)
class MultiplexCheckpoint:
    """
    Checkpoint of SAM 3.1 (``facebook/sam3.1``), whose weights Meta publishes for its own code only.

    Its configuration and processor files are those of SAM 3, so the file of its weights is what tells it from SAM 3.
    The tensors are given the names of ``transformers`` in memory each time a model is loaded; nothing is written to the
    disk. The detector and promptable segmentation are the architecture of SAM 3 with one feature level less. The
    tracker, which follows up to 16 objects at once, is another architecture that ``transformers`` does not have;
    it is in the ``sam31-tracker`` package.

    Attributes
    ----------
    checkpoint : Checkpoint
        Location of the files.

    Raises
    ------
    FileNotFoundError
        If the checkpoint has no weights of SAM 3.1.
    """

    WEIGHTS_FILE: ClassVar[str] = "sam3.1_multiplex.pt"
    COMPLEX_STORAGE: ClassVar[frozenset[str]] = frozenset({"torch.ComplexFloatStorage"})
    """Storage of the rotary position tables, plain numbers the default scan does not know."""
    SCALE_FACTORS: ClassVar[tuple[float, ...]] = (4.0, 2.0, 1.0)

    checkpoint: Checkpoint

    def __post_init__(self) -> None:
        if not self.is_present_in(self.checkpoint):
            raise FileNotFoundError(f"{self.checkpoint.location} has no {self.WEIGHTS_FILE}")

    @classmethod
    def is_present_in(cls, checkpoint: Checkpoint) -> bool:
        """
        Whether a checkpoint is one of SAM 3.1.

        Parameters
        ----------
        checkpoint : Checkpoint
            SAM 3 or SAM 3.1 checkpoint.

        Returns
        -------
        bool
            True if it has the weights file of SAM 3.1; the file is not downloaded.
        """
        return checkpoint.has_file(cls.WEIGHTS_FILE)

    @classmethod
    def refuse(cls, checkpoint: Checkpoint, task: str) -> None:
        """
        Raise if a checkpoint is one of SAM 3.1, for a task only SAM 3 can do.

        Parameters
        ----------
        checkpoint : Checkpoint
            SAM 3 or SAM 3.1 checkpoint to do the task with.
        task : str
            What SAM 3.1 is not supported for, for the message.

        Raises
        ------
        ValueError
            If the checkpoint is one of SAM 3.1.
        """
        if cls.is_present_in(checkpoint):
            raise ValueError(f"{checkpoint.location} is SAM 3.1, which is not supported for {task}; use facebook/sam3.")

    def load_detector(self, attention_implementation: str | None = None) -> Sam3Model:
        """
        Load the concept segmentation model.

        Parameters
        ----------
        attention_implementation : str | None, optional
            ``attn_implementation`` of ``transformers``; None keeps the default.

        Returns
        -------
        Sam3Model
            Model in float32 on the CPU, its weights mapped from the checkpoint file.

        Raises
        ------
        model_downloader.UnsafeFormatError
            If the settings of the checkpoint do not allow pickles.
        model_downloader.UnsafePickleError
            If the pickle imports anything but tensors.
        ValueError
            If the tensors are not those of SAM 3.1.
        """
        return self._load_model(Sam3Model, attention_implementation)

    def load_promptable_model(self) -> Sam3TrackerModel:
        """
        Load the promptable segmentation model.

        Meta's code leaves the predicted IoU of the masks as logits, of which it only takes the largest; the model gives
        their sigmoid.

        Returns
        -------
        Sam3TrackerModel
            Model in float32 on the CPU, its weights mapped from the checkpoint file.

        Raises
        ------
        model_downloader.UnsafeFormatError
            If the settings of the checkpoint do not allow pickles.
        model_downloader.UnsafePickleError
            If the pickle imports anything but tensors.
        ValueError
            If the tensors are not those of SAM 3.1.
        """
        return self._load_model(Sam3TrackerModel, None)

    def load_tracker_tensors(self) -> dict[str, torch.Tensor]:
        """
        Read the tensors neither the detector nor promptable segmentation computes with.

        Returns
        -------
        dict[str, torch.Tensor]
            Tensors of the tracker, and any unknown ones, by their name in Meta's checkpoint, mapped from the file.

        Raises
        ------
        model_downloader.UnsafeFormatError
            If the settings of the checkpoint do not allow pickles.
        model_downloader.UnsafePickleError
            If the pickle imports anything but tensors.
        """
        return TensorConverter().unconverted(self._load_tensors())

    def load_configuration(self) -> Sam3VideoConfig:
        """
        Load the configuration of the checkpoint, which is that of SAM 3, with the feature levels SAM 3.1 has.

        Returns
        -------
        Sam3VideoConfig
            Configuration of the detector and the tracker.
        """
        configuration: Sam3VideoConfig = Sam3VideoConfig.from_pretrained(**self.checkpoint.keywords)
        parts: tuple[Sam3Config, Sam3TrackerVideoConfig] = cast(
            tuple[Sam3Config, Sam3TrackerVideoConfig], (configuration.detector_config, configuration.tracker_config)
        )
        for part in parts:
            cast(Sam3VisionConfig, part.vision_config).scale_factors = list(self.SCALE_FACTORS)
        return configuration

    def load_tracker_configuration(self) -> Sam3TrackerVideoConfig:
        """
        Load the configuration of the tracker alone.

        Returns
        -------
        Sam3TrackerVideoConfig
            ``tracker_config`` of ``load_configuration``.
        """
        return cast(Sam3TrackerVideoConfig, self.load_configuration().tracker_config)

    def _load_tensors(self) -> Mapping[str, torch.Tensor]:
        return self.checkpoint.load_pickled_tensors(self.WEIGHTS_FILE, self.COMPLEX_STORAGE)

    def _load_model[ModelT: PreTrainedModel](
        self, model_class: type[ModelT], attention_implementation: str | None
    ) -> ModelT:
        weights: dict[str, torch.Tensor] = TensorConverter().convert(self._load_tensors())
        from_pretrained: Callable[..., tuple[ModelT, Mapping[str, Collection[object]]]] = cast(
            Callable[..., tuple[ModelT, Mapping[str, Collection[object]]]], model_class.from_pretrained
        )
        model, loading_info = from_pretrained(
            None,
            config=self.load_configuration(),
            state_dict=weights,
            attn_implementation=attention_implementation,
            output_loading_info=True,
        )
        problems: dict[str, list[str]] = {
            problem: sorted(str(name) for name in names)[:5] for problem, names in loading_info.items() if names
        }
        if problems:
            raise ValueError(f"{self.checkpoint.location} does not fit {model_class.__name__}: {problems}")
        return model
