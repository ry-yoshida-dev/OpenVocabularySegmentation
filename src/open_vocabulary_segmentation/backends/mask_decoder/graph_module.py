from abc import ABC, abstractmethod

import torch
from inference_engine import TorchGraphRuntime, TorchRuntime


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

    def to_graph(self, runtime: TorchRuntime) -> TorchGraphRuntime:
        """
        Run the module with PyTorch, moving and casting it in place.

        Parameters
        ----------
        runtime : TorchRuntime
            Device and precision to run on.

        Returns
        -------
        TorchGraphRuntime
            Graph taking ``input_names`` and returning ``output_names``.
        """
        return TorchGraphRuntime(self, runtime, self.input_names, self.output_names)
