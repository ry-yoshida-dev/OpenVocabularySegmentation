from collections.abc import Mapping
from types import MappingProxyType

from inference_engine import ModelRuntime, OnnxModelSource, TorchDevicePlacement

from ..parts import ModelParts, SegmenterModule
from .call_recorder import CallRecorder


class RecordedParts:
    """
    Parts of a video model that are recorded while it tracks an example video, then exported on what they received.

    A tracking part takes memories and pointers that only a tracking run produces, so a tracker exporter installs
    ``recorders`` in the model in place of its parts, tracks an example video, and exports ``onnx_models``.
    """

    def __init__(self, modules: ModelParts[SegmenterModule], device_placement: TorchDevicePlacement) -> None:
        """
        Parameters
        ----------
        modules : ModelParts[SegmenterModule]
            Modules of the parts; the field of each is its role in the export.
        device_placement : TorchDevicePlacement
            Device and precision of the example run and the export.
        """
        self._modules: Mapping[str, SegmenterModule] = modules.by_role()
        self._recorders: dict[str, CallRecorder] = {
            role: CallRecorder(module.to_runtime(device_placement)) for role, module in self._modules.items()
        }

    @property
    def recorders(self) -> Mapping[str, ModelRuntime]:
        """
        Recording parts to run the model on, by the field each part of the model goes into.

        Returns
        -------
        Mapping[str, ModelRuntime]
            Recorder by role.
        """
        return MappingProxyType(self._recorders)

    def onnx_models(self, recorded_roles: Mapping[str, str] = MappingProxyType({})) -> dict[str, OnnxModelSource]:
        """
        Every part with its recorded call with the largest inputs, to trace it on.

        No part takes a batch of requests on its first axis, so Triton serves them without batching.

        Parameters
        ----------
        recorded_roles : Mapping[str, str]
            Role whose calls a part is traced on, for parts the example run never uses; the other parts are traced
            on their own.

        Returns
        -------
        dict[str, OnnxModelSource]
            Parts to export, by role.

        Raises
        ------
        RuntimeError
            If the example run never ran a part.
        """
        return {
            role: module.onnx_source(
                self._recorders[recorded_roles.get(role, role)].example_inputs(module), is_batched=False
            )
            for role, module in self._modules.items()
        }
