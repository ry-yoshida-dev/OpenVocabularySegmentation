from abc import ABC, abstractmethod
from collections.abc import Mapping

import torch
from inference_engine import OnnxModelSource, TorchModelRuntime, TorchRuntime


class SegmenterGraphModule(torch.nn.Module, ABC):
    """
    PyTorch module of one graph of a SAM-family segmenter, taking and returning named tensors.

    The same module runs with PyTorch and is exported to ONNX, so every runtime computes the same graph. Subclasses
    wrap the image encoder or the prompt encoder and mask decoder of a ``transformers`` model and name their inputs,
    outputs and dynamic axes.
    """

    @property
    @abstractmethod
    def input_names(self) -> tuple[str, ...]:
        """
        Names of the keyword inputs of ``forward``, in order.

        Returns
        -------
        tuple[str, ...]
            Input names.
        """

    @property
    @abstractmethod
    def output_names(self) -> tuple[str, ...]:
        """
        Names of the tensors ``forward`` returns, in order.

        Returns
        -------
        tuple[str, ...]
            Output names.
        """

    @property
    @abstractmethod
    def dynamic_axes(self) -> dict[str, dict[int, str]]:
        """
        Axes of the inputs whose size varies between calls, kept dynamic in an exported graph.

        Returns
        -------
        dict[str, dict[int, str]]
            Axis names by axis index, per input name.
        """

    def to_graph(self, runtime: TorchRuntime) -> TorchModelRuntime:
        """
        Run the module with PyTorch, moving and casting it in place.

        Parameters
        ----------
        runtime : TorchRuntime
            Device and precision to run on.

        Returns
        -------
        TorchModelRuntime
            Graph taking ``input_names`` and returning ``output_names``.
        """
        return TorchModelRuntime(self, runtime, self.input_names, self.output_names)

    def to_source(self, example_inputs: Mapping[str, torch.Tensor], *, is_batched: bool) -> OnnxModelSource:
        """
        Describe the module for an export to ONNX, with its own names and dynamic axes.

        Parameters
        ----------
        example_inputs : Mapping[str, torch.Tensor]
            Tensors to trace the module on, by name; those that are none of ``input_names`` are left out.
        is_batched : bool
            Whether the first axis of every input and output is a batch of requests, along which Triton may join them.

        Returns
        -------
        OnnxModelSource
            Module with copies of its inputs.
        """
        return OnnxModelSource(
            module=self,
            example_inputs={name: example_inputs[name].clone() for name in self.input_names},
            output_names=self.output_names,
            dynamic_axes=self.dynamic_axes,
            is_batched=is_batched,
        )
