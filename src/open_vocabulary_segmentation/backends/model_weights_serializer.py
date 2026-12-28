from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import torch
from transformers import PreTrainedModel


class ModelWeightsSerializer:
    """
    Saves and restores what an export directory needs of a ``transformers`` model besides its parts: its
    configuration and the weights it keeps.

    The model has run ``install`` of its parts, so the modules the parts replace are adapters without weights;
    submodules whose work the parts do although no adapter replaces them (``removed_modules``) are left out as well.
    A model rebuilt on the meta device from the saved configuration, with the same parts installed, gets these
    weights assigned without ever materializing the replaced modules.
    """

    WEIGHTS_FILE: ClassVar[str] = "tracker_weights.pt"

    @classmethod
    def save(cls, model: PreTrainedModel, directory: Path, removed_modules: Sequence[str]) -> None:
        """
        Save the configuration of a model running its parts and the weights it keeps.

        Parameters
        ----------
        model : PreTrainedModel
            Model after the ``install`` of its parts, in float32 on the CPU.
        directory : Path
            Existing export directory.
        removed_modules : Sequence[str]
            Attribute names of the submodules of ``model`` to leave out.
        """
        model.config.save_pretrained(str(directory))
        prefixes: tuple[str, ...] = tuple(f"{name}." for name in removed_modules)
        weights: dict[str, torch.Tensor] = {
            name: tensor.detach().clone()
            for name, tensor in model.state_dict().items()
            if not name.startswith(prefixes)
        }
        torch.save(weights, directory / cls.WEIGHTS_FILE)

    @classmethod
    def load(cls, model: PreTrainedModel, directory: Path, removed_modules: Sequence[str]) -> None:
        """
        Remove the left-out submodules of a rebuilt model and assign it the saved weights.

        Parameters
        ----------
        model : PreTrainedModel
            Model built on the meta device from the saved configuration, after the ``install`` of its parts.
        directory : Path
            Export directory.
        removed_modules : Sequence[str]
            Attribute names of the submodules left out by ``save``.
        """
        for name in removed_modules:
            setattr(model, name, None)
        weights: dict[str, torch.Tensor] = torch.load(
            directory / cls.WEIGHTS_FILE, map_location="cpu", weights_only=True
        )
        model.load_state_dict(weights, strict=True, assign=True)
