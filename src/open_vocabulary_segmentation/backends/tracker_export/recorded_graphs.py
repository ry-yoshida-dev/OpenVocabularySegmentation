import dataclasses
from collections.abc import Mapping
from types import MappingProxyType

from inference_engine import GraphExporter, TorchRuntime

from ..mask_decoder import SegmenterGraphModule
from ..memory_tracker.graphs import ExportableRotaryEncoding, MemoryTrackerModules
from ..sam3.graphs import Sam3ConceptModules
from .graph_call_recorder import GraphCallRecorder


class RecordedGraphs:
    """
    Graphs of a video model that are recorded while it tracks an example video, then exported on what they received.

    A tracking graph takes memories and pointers that only a tracking run produces, so a tracker exporter installs
    ``recorders`` in the model in place of its graphs, tracks an example video, and calls ``export``.
    """

    def __init__(self, modules: MemoryTrackerModules | Sam3ConceptModules, runtime: TorchRuntime) -> None:
        """
        Parameters
        ----------
        modules : MemoryTrackerModules | Sam3ConceptModules
            Modules of the graphs, each named by its field, which is its role in the export; a field of None is left
            out.
        runtime : TorchRuntime
            Device and precision of the example run and the export.
        """
        self._modules: dict[str, SegmenterGraphModule] = {}
        for module_field in dataclasses.fields(modules):
            module: SegmenterGraphModule | None = getattr(modules, module_field.name)
            if module is not None:
                self._modules[module_field.name] = module
        self._recorders: dict[str, GraphCallRecorder] = {
            role: GraphCallRecorder(module.to_graph(runtime)) for role, module in self._modules.items()
        }

    @property
    def recorders(self) -> Mapping[str, GraphCallRecorder]:
        """
        Recording graphs to run the model on, which are also the fields of its towers.

        Returns
        -------
        Mapping[str, GraphCallRecorder]
            Recorder by role.
        """
        return MappingProxyType(self._recorders)

    def export(
        self, exporter: GraphExporter, recorded_roles: Mapping[str, str] = MappingProxyType({})
    ) -> dict[str, str]:
        """
        Export every graph on its recorded call with the largest inputs, inside ``ExportableRotaryEncoding``.

        No graph takes a batch of requests on its first axis, so Triton serves them without batching.

        Parameters
        ----------
        exporter : GraphExporter
            Export to add the graphs to.
        recorded_roles : Mapping[str, str]
            Role whose calls a graph is traced on, for graphs the example run never uses; the other graphs are traced
            on their own.

        Returns
        -------
        dict[str, str]
            Name to record in the manifest, by role.

        Raises
        ------
        RuntimeError
            If the example run never ran a graph.
        """
        with ExportableRotaryEncoding():
            return {
                role: exporter.export(
                    role,
                    module,
                    self._recorders[recorded_roles.get(role, role)].example_inputs(module),
                    module.output_names,
                    module.dynamic_axes,
                    is_batched=False,
                )
                for role, module in self._modules.items()
            }
