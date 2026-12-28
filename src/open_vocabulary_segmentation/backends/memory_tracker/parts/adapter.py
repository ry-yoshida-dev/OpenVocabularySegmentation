from collections.abc import Mapping

import torch
from inference_engine import HostUploader, ModelRuntime


class RuntimeAdapter(torch.nn.Module):
    """
    Module standing in for a module of a ``transformers`` video model, taking its call signature and running a part.

    The part may run on another device or in another precision than the model, as an exported part does: its
    floating-point outputs are returned on the device and in the dtype of a reference input.
    """

    @staticmethod
    def run(part: ModelRuntime, inputs: Mapping[str, torch.Tensor], like: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Run a part and return its outputs where the model computes.

        Parameters
        ----------
        part : ModelRuntime
            Part to run.
        inputs : Mapping[str, torch.Tensor]
            Exactly the inputs of the part.
        like : torch.Tensor
            Input whose device and dtype the floating-point outputs take.

        Returns
        -------
        dict[str, torch.Tensor]
            Outputs of the part by name.
        """
        outputs: dict[str, torch.Tensor] = part.run_tensors(inputs)
        return {
            name: HostUploader.move(tensor, like.device, like.dtype if tensor.is_floating_point() else None)
            for name, tensor in outputs.items()
        }
