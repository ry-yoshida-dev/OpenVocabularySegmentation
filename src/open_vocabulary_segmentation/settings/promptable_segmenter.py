from dataclasses import dataclass, field

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from ..backends import PromptableBackend


@dataclass(frozen=True, kw_only=True)
class PromptableSegmenterSettings:
    """
    Everything ``load_promptable_segmenter`` needs to load and run a promptable segmenter: the
    ``promptable_segmenter`` section of a configuration, as in the YAML presets under ``config/promptable``.

    Prompt coordinates are model inputs too: in ``bfloat16`` a point near the far edge of a 1024-pixel model input is
    rounded to a few pixels, as in the ``transformers`` reference usage; use ``float32`` when clicks must be exact.

    Attributes
    ----------
    backend : PromptableBackend
        Model family able to load ``weights``.
    weights : WeightsSettings
        Checkpoint to load; with ``execution.runtime`` ``ONNX`` or ``TRITON``,
        a directory ``PromptableSegmenterOnnxExporter`` of ``backends.sam.mask_decoder.export.onnx`` wrote for that
        runtime.
    decode_batch_size : int
        Maximum number of object prompts decoded per forward pass.
    execution : RuntimeSettings
        How the segmenter runs: device, precision, images encoded per forward pass, and PyTorch, ONNX Runtime or
        Triton. Florence-2 runs with PyTorch only.

    Raises
    ------
    ValueError
        If ``decode_batch_size`` is not positive.
    """

    backend: PromptableBackend
    weights: WeightsSettings
    decode_batch_size: int = 64
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)

    def __post_init__(self) -> None:
        if self.decode_batch_size <= 0:
            raise ValueError(f"decode_batch_size must be positive. got {self.decode_batch_size}")
