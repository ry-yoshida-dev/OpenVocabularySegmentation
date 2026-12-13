from collections.abc import Mapping

import torch
from inference_engine import Array, GraphRuntime


class GraphCallRecorder(GraphRuntime):
    """
    Graph that runs another and records the inputs of every call, which an exporter traces the graph on.
    """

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
    def calls(self) -> tuple[dict[str, torch.Tensor], ...]:
        """
        Inputs of every call so far, in order.

        Returns
        -------
        tuple[dict[str, torch.Tensor], ...]
            Inputs by name, one mapping per call.
        """
        return tuple(self._calls)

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
