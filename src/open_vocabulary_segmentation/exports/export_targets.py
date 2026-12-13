import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from inference_engine import (
    ExportManifestFile,
    GraphExportTarget,
    OnnxFileTarget,
    RuntimeKind,
    TritonModelConfig,
    TritonModelRepository,
    TritonRepositoryTarget,
)


@dataclass(frozen=True)
class ExportTargets:
    """
    Where the graphs of one export go: graphs whose first axis is a batch of requests, and the other graphs.

    As ONNX files, both are the files of one directory. In a Triton model repository, both prefix their model names
    alike; the batched graphs get the serving options given, the others ``max_batch_size`` 0, since their first axis
    is not a batch of requests.

    Attributes
    ----------
    batched : GraphExportTarget
        Target of the graphs taking a batch of requests.
    unbatched : GraphExportTarget
        Target of the other graphs.
    """

    TRITON_REPOSITORY_DIRECTORY: ClassVar[str] = ExportManifestFile.TRITON_REPOSITORY_DIRECTORY

    batched: GraphExportTarget
    unbatched: GraphExportTarget

    @property
    def runtime(self) -> RuntimeKind:
        """
        Runtime the graphs are exported for.

        Returns
        -------
        RuntimeKind
            ``ONNX`` or ``TRITON``.
        """
        return self.batched.runtime

    @classmethod
    def onnx(cls, directory: Path) -> "ExportTargets":
        """
        Targets writing ONNX files into a directory.

        Parameters
        ----------
        directory : Path
            Export directory; created when missing.

        Returns
        -------
        ExportTargets
            One ``OnnxFileTarget`` for every graph.
        """
        target: OnnxFileTarget = OnnxFileTarget(directory)
        return cls(batched=target, unbatched=target)

    @classmethod
    def triton(
        cls, directory: Path, weights_path: str, model_name_prefix: str | None, config: TritonModelConfig | None
    ) -> "ExportTargets":
        """
        Targets adding models to the Triton model repository ``directory/TRITON_REPOSITORY_DIRECTORY``.

        Parameters
        ----------
        directory : Path
            Export directory; created when missing.
        weights_path : str
            Exported checkpoint, whose last component is the default prefix.
        model_name_prefix : str | None
            Prefix of the model names; None takes the last component of ``weights_path``.
        config : TritonModelConfig | None
            Serving options of the batched graphs; None runs every request as sent with ONNX Runtime.

        Returns
        -------
        ExportTargets
            Two ``TritonRepositoryTarget`` of one repository.
        """
        repository: TritonModelRepository = TritonModelRepository(directory / cls.TRITON_REPOSITORY_DIRECTORY)
        prefix: str = Path(weights_path).name if model_name_prefix is None else model_name_prefix
        batched_config: TritonModelConfig = TritonModelConfig() if config is None else config
        return cls(
            batched=TritonRepositoryTarget(repository, prefix, batched_config),
            unbatched=TritonRepositoryTarget(repository, prefix, dataclasses.replace(batched_config, max_batch_size=0)),
        )
