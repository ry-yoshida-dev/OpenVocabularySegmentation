from collections.abc import Mapping

import torch
from inference_engine import Array, ModelRuntime


class RecordingRuntime(ModelRuntime):
    """Part that runs another and records the inputs and outputs of every call."""

    def __init__(self, part: ModelRuntime) -> None:
        self.part: ModelRuntime = part
        self.calls: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []

    @property
    def input_names(self) -> tuple[str, ...]:
        return self.part.input_names

    @property
    def output_names(self) -> tuple[str, ...]:
        return self.part.output_names

    @property
    def tensor_device(self) -> torch.device:
        return self.part.tensor_device

    def run_tensors(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        outputs: dict[str, torch.Tensor] = self.part.run_tensors(inputs)
        self.calls.append((dict(inputs), outputs))
        return outputs

    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        return self.part.run(inputs)
