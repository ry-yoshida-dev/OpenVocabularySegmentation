from dataclasses import dataclass, field

from ...settings import PromptableSegmenterSettings
from .options import MaskGenerationOptions


@dataclass(frozen=True, kw_only=True)
class MaskGeneratorSettings:
    """
    Everything ``MaskGeneratorLoader`` needs to load a mask generator: the ``mask_generator`` section of a
    configuration, as in the YAML presets under ``config/mask_generation``.

    Attributes
    ----------
    segmenter : PromptableSegmenterSettings
        Promptable segmenter prompted with the point grids.
    options : MaskGenerationOptions
        Grid, crop and filtering parameters.
    """

    segmenter: PromptableSegmenterSettings
    options: MaskGenerationOptions = field(default_factory=MaskGenerationOptions)
