import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar, cast

from inference_engine import RuntimeKind

from ..options import PromptableBackend


@dataclass(frozen=True, kw_only=True)
class PromptableExportManifest:
    """
    What an export directory of a promptable segmenter holds besides its graphs and processor, saved as
    ``MANIFEST_FILE``.

    Attributes
    ----------
    backend : PromptableBackend
        Family of the exported checkpoint.
    source_weights_path : str
        Checkpoint the graphs were exported from, for reference.
    runtime : RuntimeKind
        ``ONNX`` when the graphs are files of the directory, ``TRITON`` when they are served by Triton.
    image_encoder : str
        Image encoder graph: its file name in the directory, or its Triton model name.
    single_mask_decoder : str
        Decoder graph of the one-mask head, named likewise.
    multi_mask_decoder : str
        Decoder graph of the three-mask head, named likewise.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or a graph name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "promptable_export.json"
    TRITON_REPOSITORY_DIRECTORY: ClassVar[str] = "model_repository"

    backend: PromptableBackend
    source_weights_path: str
    runtime: RuntimeKind
    image_encoder: str
    single_mask_decoder: str
    multi_mask_decoder: str

    def __post_init__(self) -> None:
        if self.runtime is RuntimeKind.PYTORCH:
            raise ValueError(f"an export holds graphs for ONNX Runtime or Triton. got {self.runtime}")
        if not all(name.strip() for name in (self.image_encoder, self.single_mask_decoder, self.multi_mask_decoder)):
            raise ValueError("image_encoder, single_mask_decoder and multi_mask_decoder must not be blank.")

    @classmethod
    def read(cls, directory: Path) -> "PromptableExportManifest":
        """
        Read the manifest of an export directory.

        Parameters
        ----------
        directory : Path
            Export directory.

        Returns
        -------
        PromptableExportManifest
            Recorded manifest.

        Raises
        ------
        FileNotFoundError
            If the directory has no manifest.
        KeyError
            If a value is missing.
        TypeError
            If a value has the wrong type.
        ValueError
            If an enum value is unknown or a value is invalid.
        """
        path: Path = directory / cls.MANIFEST_FILE
        if not path.is_file():
            raise FileNotFoundError(
                f"{directory} is not a promptable segmenter export: {cls.MANIFEST_FILE} is missing."
            )
        document: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise TypeError(f"{path} must hold a JSON object.")
        values: dict[str, object] = cast(dict[str, object], document)
        return cls(
            backend=PromptableBackend(cls._typed(values, "backend", str)),
            source_weights_path=cls._typed(values, "source_weights_path", str),
            runtime=RuntimeKind(cls._typed(values, "runtime", str)),
            image_encoder=cls._typed(values, "image_encoder", str),
            single_mask_decoder=cls._typed(values, "single_mask_decoder", str),
            multi_mask_decoder=cls._typed(values, "multi_mask_decoder", str),
        )

    def write(self, directory: Path) -> None:
        """
        Save the manifest into an export directory.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        """
        (directory / self.MANIFEST_FILE).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def _typed[ValueT](values: dict[str, object], key: str, value_type: type[ValueT]) -> ValueT:
        if key not in values:
            raise KeyError(f"the promptable segmenter export manifest lacks {key!r}.")
        value: object = values[key]
        if not isinstance(value, value_type) or isinstance(value, bool):
            raise TypeError(f"{key} must be {value_type}. got {value!r}")
        return value
