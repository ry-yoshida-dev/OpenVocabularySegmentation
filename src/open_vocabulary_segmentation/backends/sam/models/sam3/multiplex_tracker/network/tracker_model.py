from collections.abc import Mapping
from typing import Self, cast

import torch
from transformers import Sam3TrackerMaskDecoderConfig, Sam3TrackerModel, Sam3TrackerVideoConfig

from ...multiplex_checkpoint import TENSOR_RULES, UNUSED_TENSORS, MultiplexCheckpoint, TensorConverter
from .object_pointers import ObjectPointers
from .prompt_network import PromptNetwork
from .propagation_network import PropagationNetwork
from .tensor_names import TRACKER_RULES


class MultiplexTrackerModel(torch.nn.Module):
    """
    Video tracker of SAM 3.1, which follows up to 16 objects in one pass.

    Attributes
    ----------
    prompting : PromptNetwork
        Image backbone, and segmentation of the prompted objects.
    propagation : PropagationNetwork
        Tracking of the objects from frame to frame.
    pointers : ObjectPointers
        Projections to object pointers, which both share.
    """

    def __init__(self, config: Sam3TrackerVideoConfig, promptable: Sam3TrackerModel) -> None:
        """
        Parameters
        ----------
        config : Sam3TrackerVideoConfig
            Sizes of the tracker.
        promptable : Sam3TrackerModel
            Promptable segmentation model of the same checkpoint.
        """
        super().__init__()
        self.pointers: ObjectPointers = ObjectPointers(config.memory_attention_hidden_size)
        self.prompting: PromptNetwork = PromptNetwork(promptable, self.pointers)
        self.propagation: PropagationNetwork = PropagationNetwork(
            config,
            # A loaded model has its attention implementation chosen; the configuration of the tracker has none.
            cast(Sam3TrackerMaskDecoderConfig, promptable.config.mask_decoder_config),
            self.pointers,
        )

    @classmethod
    def from_checkpoint(cls, checkpoint: MultiplexCheckpoint) -> Self:
        """
        Load the model of a checkpoint.

        Parameters
        ----------
        checkpoint : MultiplexCheckpoint
            SAM 3.1 checkpoint.

        Returns
        -------
        Self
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
        promptable: Sam3TrackerModel = checkpoint.load_promptable_model()
        with torch.device("meta"):
            model: Self = cls(checkpoint.load_tracker_configuration(), promptable)
        model.load_tracker_tensors(checkpoint.load_tensors())
        return model.eval()

    def to_model(self, values: torch.Tensor) -> torch.Tensor:
        """
        Move remembered values to the device and type of the model.

        Parameters
        ----------
        values : torch.Tensor
            Floating-point values on any device.

        Returns
        -------
        torch.Tensor
            Values the model reads.
        """
        parameter: torch.Tensor = self.pointers.absent.weight
        return values.to(parameter.dtype).to(parameter.device, non_blocking=True)

    def load_tracker_tensors(self, tensors: Mapping[str, torch.Tensor]) -> None:
        """
        Take the weights besides those of promptable segmentation from the tensors of a checkpoint.

        Parameters
        ----------
        tensors : Mapping[str, torch.Tensor]
            Every tensor of the checkpoint by its name.

        Raises
        ------
        ValueError
            If the tensors are not those of SAM 3.1.
        """
        weights: dict[str, torch.Tensor] = TensorConverter(TRACKER_RULES, UNUSED_TENSORS).convert(
            {name: tensor for name, tensor in tensors.items() if not any(rule.is_for(name) for rule in TENSOR_RULES)}
        )
        # The shared pointers and the promptable model are also reached through the other modules.
        own_names: set[str] = {name for name in self.state_dict() if not name.startswith("prompting.promptable.")}
        own_names = {
            name for name in own_names if not name.startswith(("prompting.pointers.", "propagation.pointers."))
        }
        if own_names != set(weights):
            raise ValueError(
                f"the SAM 3.1 checkpoint does not fit the tracker: missing {sorted(own_names - set(weights))[:5]}, "
                + f"unexpected {sorted(set(weights) - own_names)[:5]}"
            )
        self.load_state_dict(weights, strict=False, assign=True)
