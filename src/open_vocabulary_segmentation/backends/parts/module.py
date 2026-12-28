from abc import ABC, abstractmethod
from collections.abc import Mapping

import torch
from inference_engine import OnnxModelSource, TorchDevicePlacement, TorchModelRuntime


class SegmenterModule(torch.nn.Module, ABC):
    """
    PyTorch module of one part of a SAM-family segmenter, taking and returning named tensors.

    The same module runs with PyTorch and is exported to ONNX, so every runtime computes the same part. Subclasses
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
        Axes of the inputs whose size varies between calls, kept dynamic in an exported part.

        Returns
        -------
        dict[str, dict[int, str]]
            Axis names by axis index, per input name.
        """

    def to_runtime(self, device_placement: TorchDevicePlacement) -> TorchModelRuntime:
        """
        Run the module with PyTorch, moving and casting it in place.

        Parameters
        ----------
        device_placement : TorchDevicePlacement
            Device and precision to run on.

        Returns
        -------
        TorchModelRuntime
            Part taking ``input_names`` and returning ``output_names``.
        """
        return TorchModelRuntime(self, device_placement, self.input_names, self.output_names)

    def onnx_source(self, example_inputs: Mapping[str, torch.Tensor], is_batched: bool) -> OnnxModelSource:
        """
        The module with what tracing it needs, to export it.

        Parameters
        ----------
        example_inputs : Mapping[str, torch.Tensor]
            Tensors on the device of the module, by name; those that are no input of the module are left out.
        is_batched : bool
            Whether the first axis of every input and output is a batch of requests, along which Triton may join them.

        Returns
        -------
        OnnxModelSource
            Module, example inputs, output names and dynamic axes.
        """
        return OnnxModelSource(
            module=self,
            # Tensors computed in inference mode cannot be traced; their copies can.
            example_inputs={name: example_inputs[name].clone() for name in self.input_names},
            output_names=self.output_names,
            dynamic_axes=self.dynamic_axes,
            is_batched=is_batched,
        )
