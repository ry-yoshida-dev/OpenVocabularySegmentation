from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import override

from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from transformers import PreTrainedModel, ProcessorMixin

from ..export_manifest import SegmenterExportManifest
from ..model_weights_serializer import ModelWeightsSerializer


@dataclass(frozen=True, kw_only=True, eq=False)
class TrackerOnnxSource[ManifestT: SegmenterExportManifest](OnnxCheckpointSource[ManifestT]):
    """
    What is exported of a video model that tracked an example video on ``RecordedParts``: those parts, its processor,
    its configuration and the weights it keeps.

    Attributes
    ----------
    manifest_class : type[ManifestT]
        Manifest of the export, with one field per part.
    source_weights_path : str
        Checkpoint the model comes from.
    onnx_models : Mapping[str, OnnxModelSource]
        Parts to export, by their field of the manifest (``RecordedParts.onnx_models``).
    model : PreTrainedModel
        Video model running the parts, in float32 on the CPU.
    removed_modules : Sequence[str]
        Submodules of ``model`` the parts replace although no adapter stands in for them, left out of its weights.
    processor : ProcessorMixin
        Processor of the checkpoint.
    """

    manifest_class: type[ManifestT]
    source_weights_path: str
    onnx_models: Mapping[str, OnnxModelSource]
    model: PreTrainedModel
    removed_modules: Sequence[str]
    processor: ProcessorMixin

    @override
    def models(self) -> Mapping[str, OnnxModelSource]:
        """
        The recorded parts.

        Returns
        -------
        Mapping[str, OnnxModelSource]
            ``onnx_models``.
        """
        return self.onnx_models

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        """
        Save the processor and what the model keeps besides its parts.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        runtime : RuntimeKind
            Runtime the parts were exported for.
        model_names : Mapping[str, str]
            Name to record of every part, by role.
        """
        self.processor.save_pretrained(str(directory))
        ModelWeightsSerializer.save(self.model, directory, self.removed_modules)

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> ManifestT:
        """
        Record the checkpoint and the parts.

        Parameters
        ----------
        runtime : RuntimeKind
            Runtime the parts were exported for.
        model_names : Mapping[str, str]
            Name to record of every part, by role.

        Returns
        -------
        ManifestT
            Manifest of the export.
        """
        return self.manifest_class.of_models(self.source_weights_path, runtime, model_names)
