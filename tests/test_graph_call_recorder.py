import pytest
import torch
from inference_engine import Array, ModelRuntime
from recording_graph import RecordingGraph

from open_vocabulary_segmentation.backends.tracker_export import GraphCallRecorder


class MetaGraph(ModelRuntime):
    """Graph whose tensors stay on the meta device, as those of a GPU session stay on the GPU."""

    @property
    def input_names(self) -> tuple[str, ...]:
        return ("values",)

    @property
    def output_names(self) -> tuple[str, ...]:
        return ("values",)

    @property
    def tensor_device(self) -> torch.device:
        return torch.device("meta")

    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        return inputs


@pytest.mark.parametrize("wrapper", [GraphCallRecorder, RecordingGraph])
def test_a_recorded_graph_reports_the_device_its_outputs_stay_on(
    wrapper: type[GraphCallRecorder] | type[RecordingGraph],
) -> None:
    assert wrapper(MetaGraph()).tensor_device == torch.device("meta")
