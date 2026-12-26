from collections.abc import Mapping

import torch
from inference_engine import Array, GraphRuntime


class RecordingGraph(GraphRuntime):
    """Graph that runs another and records the inputs and outputs of every call."""

    def __init__(self, graph: GraphRuntime) -> None:
        self.graph: GraphRuntime = graph
        self.calls: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []

    @property
    def input_names(self) -> tuple[str, ...]:
        return self.graph.input_names

    @property
    def output_names(self) -> tuple[str, ...]:
        return self.graph.output_names

    @property
    def tensor_device(self) -> torch.device:
        return self.graph.tensor_device

    def run_tensors(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        outputs: dict[str, torch.Tensor] = self.graph.run_tensors(inputs)
        self.calls.append((dict(inputs), outputs))
        return outputs

    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        return self.graph.run(inputs)
