from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from inference_engine import ExportManifest, ModelRuntime, RuntimeKind, RuntimeSettings


@dataclass(frozen=True, kw_only=True)
class SegmenterExportManifest(ExportManifest, ABC):
    """
    What the manifests of every exported segmenter and tracker share: the exported checkpoint and opening the models.

    Attributes
    ----------
    source_weights_path : str
        Checkpoint the models were exported from.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or a model name is blank.
    """

    source_weights_path: str

    @classmethod
    def of_models(cls, source_weights_path: str, runtime: RuntimeKind, model_names: Mapping[str, str]) -> Self:
        """
        Record an export whose manifest holds nothing but its models, one field per role.

        Parameters
        ----------
        source_weights_path : str
            Checkpoint the models were exported from.
        runtime : RuntimeKind
            Runtime the models were exported for.
        model_names : Mapping[str, str]
            Name to record of every model, by role.

        Returns
        -------
        Self
            Manifest of the export.
        """
        return cls(source_weights_path=source_weights_path, runtime=runtime, **model_names)

    def open_models(self, execution: RuntimeSettings, directory: Path) -> dict[str, ModelRuntime]:
        """
        Open every model of the export with the runtime of ``execution``.

        Parameters
        ----------
        execution : RuntimeSettings
            Runtime the export was made for, with its device or server.
        directory : Path
            Export directory the manifest was read from.

        Returns
        -------
        dict[str, ModelRuntime]
            Model by its role in ``recorded_models``.

        Raises
        ------
        ValueError
            If the export was made for another runtime.
        """
        self.check_runtime(execution.runtime, directory)
        return {role: execution.open_model(directory, name) for role, name in self.recorded_models().items()}
