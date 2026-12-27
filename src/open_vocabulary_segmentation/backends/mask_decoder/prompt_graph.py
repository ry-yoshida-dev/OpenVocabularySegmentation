from typing import ClassVar

from .graph_module import SegmenterGraphModule
from .prompt_arrays import PromptArrays
from .prompt_embedding import PromptEmbedding, PromptEncoderModule


class MaskDecoderGraph(SegmenterGraphModule):
    """
    Prompt encoder and mask decoder graph of a SAM-family model with one mask head: the features of one image and
    ``PromptArrays`` in, ``masks`` (1, N, K, h, w) and ``iou_scores`` (1, N, K) out.

    The prompt and token counts stay dynamic. Subclasses set ``FEATURE_NAMES`` to the outputs of their image encoder
    and run the decoder of their model on ``prompt_embedding``'s output.
    """

    FEATURE_NAMES: ClassVar[tuple[str, ...]]
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = ("masks", "iou_scores")
    PROMPT_AXIS: ClassVar[str] = "prompts"
    TOKEN_AXIS: ClassVar[str] = "tokens"

    def __init__(self, prompt_encoder: PromptEncoderModule, is_multimask: bool) -> None:
        """
        Parameters
        ----------
        prompt_encoder : PromptEncoderModule
            Prompt encoder of the model.
        is_multimask : bool
            Whether the graph returns the three-mask head (K = 3) or the one-mask head (K = 1).
        """
        super().__init__()
        self.prompt_embedding: PromptEmbedding = PromptEmbedding(prompt_encoder)
        self.is_multimask: bool = is_multimask

    @property
    def input_names(self) -> tuple[str, ...]:
        return (*self.FEATURE_NAMES, *PromptArrays.INPUT_NAMES)

    @property
    def output_names(self) -> tuple[str, ...]:
        return self.OUTPUT_NAMES

    @property
    def dynamic_axes(self) -> dict[str, dict[int, str]]:
        return {
            "points": {1: self.PROMPT_AXIS, 2: self.TOKEN_AXIS},
            "labels": {1: self.PROMPT_AXIS, 2: self.TOKEN_AXIS},
            "attention_similarity": {0: self.PROMPT_AXIS},
            "target_embedding": {1: self.PROMPT_AXIS},
        }
