from collections.abc import Mapping
from typing import ClassVar

import torch
from inference_engine import Array, GraphRuntime

from ..backends.mask_decoder import SegmenterGraphModule


class GraphCallRecorder(GraphRuntime):
    """
    Graph that runs another and records the inputs of every call, which an exporter traces the graph on.
    """

    MINIMUM_DYNAMIC_SIZE: ClassVar[int] = 2

    def __init__(self, graph: GraphRuntime) -> None:
        """
        Parameters
        ----------
        graph : GraphRuntime
            Graph to run.
        """
        self._graph: GraphRuntime = graph
        self._calls: list[dict[str, torch.Tensor]] = []

    @property
    def input_names(self) -> tuple[str, ...]:
        """
        Inputs of the recorded graph.

        Returns
        -------
        tuple[str, ...]
            Input names.
        """
        return self._graph.input_names

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Outputs of the recorded graph.

        Returns
        -------
        tuple[str, ...]
            Output names.
        """
        return self._graph.output_names

    @property
    def tensor_device(self) -> torch.device:
        """
        Device the recorded graph returns outputs on.

        Returns
        -------
        torch.device
            Device of the ``run_tensors`` outputs.
        """
        return self._graph.tensor_device

    @property
    def calls(self) -> tuple[dict[str, torch.Tensor], ...]:
        """
        Inputs of every call so far, in order.

        Returns
        -------
        tuple[dict[str, torch.Tensor], ...]
            Inputs by name, one mapping per call.
        """
        return tuple(self._calls)

    def example_inputs(self, module: SegmenterGraphModule) -> dict[str, torch.Tensor]:
        """
        Inputs to trace the module of the graph on: the recorded call with the largest inputs, repeated along the
        dynamic axes of the module to at least ``MINIMUM_DYNAMIC_SIZE``, so the exporter keeps them dynamic.

        Parameters
        ----------
        module : SegmenterGraphModule
            Module of the graph, with the inputs and dynamic axes it is exported with.

        Returns
        -------
        dict[str, torch.Tensor]
            Copies of the inputs of the module, by name.

        Raises
        ------
        RuntimeError
            If the graph never ran.
        """
        if not self._calls:
            raise RuntimeError(f"the example run never ran the graph with outputs {module.output_names}.")
        call: dict[str, torch.Tensor] = max(
            self._calls, key=lambda inputs: sum(tensor.numel() for tensor in inputs.values())
        )
        examples: dict[str, torch.Tensor] = {}
        for name in module.input_names:
            example: torch.Tensor = call[name]
            for axis in module.dynamic_axes.get(name, {}):
                if example.shape[axis] < self.MINIMUM_DYNAMIC_SIZE:
                    repeats: list[int] = [1] * example.dim()
                    repeats[axis] = self.MINIMUM_DYNAMIC_SIZE
                    example = example.repeat(*repeats)
            examples[name] = example.clone()
        return examples

    def run_tensors(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Run the graph and record its inputs.

        Parameters
        ----------
        inputs : Mapping[str, torch.Tensor]
            Inputs of the graph.

        Returns
        -------
        dict[str, torch.Tensor]
            Outputs of the graph.
        """
        self._calls.append({name: tensor.detach().clone() for name, tensor in inputs.items()})
        return self._graph.run_tensors(inputs)

    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        return self._graph.run(inputs)
