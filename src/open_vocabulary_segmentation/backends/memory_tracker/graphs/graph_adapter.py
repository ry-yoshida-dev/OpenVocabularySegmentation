from collections.abc import Mapping

import torch
from inference_engine import GraphRuntime


class GraphAdapter(torch.nn.Module):
    """
    Module standing in for a module of a ``transformers`` video model, taking its call signature and running a graph.

    The graph may run on another device or in another precision than the model, as an exported graph does: its
    floating-point outputs are returned on the device and in the dtype of a reference input.
    """

    @staticmethod
    def run(graph: GraphRuntime, inputs: Mapping[str, torch.Tensor], like: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Run a graph and return its outputs where the model computes.

        Parameters
        ----------
        graph : GraphRuntime
            Graph to run.
        inputs : Mapping[str, torch.Tensor]
            Exactly the inputs of the graph.
        like : torch.Tensor
            Input whose device and dtype the floating-point outputs take.

        Returns
        -------
        dict[str, torch.Tensor]
            Outputs of the graph by name.
        """
        outputs: dict[str, torch.Tensor] = graph.run_tensors(inputs)
        return {
            name: tensor.to(device=like.device, dtype=like.dtype)
            if tensor.is_floating_point()
            else tensor.to(like.device)
            for name, tensor in outputs.items()
        }
