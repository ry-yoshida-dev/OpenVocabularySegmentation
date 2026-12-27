from collections.abc import Sequence
from typing import ClassVar

import numpy as np
import pytest
import torch
from inference_engine import Array, Device, ModelRuntime, RuntimeSettings
from PIL import Image
from torch.nn import functional

from open_vocabulary_segmentation import PromptableBackend, PromptableSegmenterSettings
from open_vocabulary_segmentation.backends.checkpoint_config import CheckpointConfig
from open_vocabulary_segmentation.backends.mask_decoder import (
    MaskDecoderModules,
    MaskDecoderSegmenter,
    MaskDecoderTowers,
    PointLabel,
    PreprocessedImages,
    PromptArrays,
)
from open_vocabulary_segmentation.promptable import ModelFrame

INPUT_SIZE: int = 16
EMBEDDING_SIZE: int = 4
INSIDE_LOGIT: float = 10.0
CANDIDATE_SCORES: tuple[float, float, float] = (0.5, 0.9, 0.7)
SINGLE_SCORE: float = 0.8


def patch_checkpoint(monkeypatch: pytest.MonkeyPatch, model_type: str) -> None:
    def read_model_type(weights_path: str) -> str:
        return model_type

    monkeypatch.setattr(CheckpointConfig, "read_model_type", staticmethod(read_model_type))


def build_promptable_settings(
    backend: PromptableBackend = PromptableBackend.SAM2, decode_batch_size: int = 64, weights_path: str = "stub"
) -> PromptableSegmenterSettings:
    return PromptableSegmenterSettings(
        backend=backend,
        weights_path=weights_path,
        execution=RuntimeSettings(batch_size=2, device=Device.CPU),
        decode_batch_size=decode_batch_size,
    )


class StubCalls:
    """Calls the stub graphs received, shared by the graphs of one segmenter."""

    def __init__(self) -> None:
        self.embedded_batch_sizes: list[int] = []
        self.decoded_prompt_counts: list[int] = []
        self.multimask_flags: list[bool] = []
        self.decoded_inputs: list[dict[str, Array]] = []


class StubImageEncoder(ModelRuntime):
    """
    Image encoder of a 4x4 embedding with a constant channel and a channel rising from left to right, so appearances
    learned on the right resemble the right edge most.
    """

    def __init__(self, calls: StubCalls) -> None:
        self.calls: StubCalls = calls

    @property
    def input_names(self) -> tuple[str, ...]:
        return ("pixel_values",)

    @property
    def output_names(self) -> tuple[str, ...]:
        return ("image_embeddings",)

    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        batch_size: int = int(inputs["pixel_values"].shape[0])
        self.calls.embedded_batch_sizes.append(batch_size)
        embedding: Array = np.ones((batch_size, 2, EMBEDDING_SIZE, EMBEDDING_SIZE), dtype=np.float32)
        embedding[:, 1] = np.arange(EMBEDDING_SIZE, dtype=np.float32)[None, None, :]
        return {"image_embeddings": embedding}


class StubMaskDecoder(ModelRuntime):
    """
    Mask decoder painting the mask prompt, boxes and 3x3 squares around positive points into its logits, so masks are
    predictable; the low-resolution logits are the 16x16 input frame itself. With the three-mask head the candidates
    get the scores of ``CANDIDATE_SCORES``.
    """

    def __init__(self, calls: StubCalls, is_multimask: bool) -> None:
        self.calls: StubCalls = calls
        self.is_multimask: bool = is_multimask

    @property
    def input_names(self) -> tuple[str, ...]:
        return ("image_embeddings", *PromptArrays.INPUT_NAMES)

    @property
    def output_names(self) -> tuple[str, ...]:
        return ("masks", "iou_scores")

    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        points: Array = inputs["points"][0]
        labels: Array = inputs["labels"][0]
        prompt_count: int = int(labels.shape[0])
        self.calls.decoded_prompt_counts.append(prompt_count)
        self.calls.multimask_flags.append(self.is_multimask)
        self.calls.decoded_inputs.append(inputs)
        logits: torch.Tensor = torch.full((prompt_count, INPUT_SIZE, INPUT_SIZE), -INSIDE_LOGIT)
        if float(inputs["has_mask"][0]) == 1.0:
            mask_input: torch.Tensor = torch.from_numpy(inputs["mask_input"]).float()
            logits = functional.interpolate(mask_input, size=(INPUT_SIZE, INPUT_SIZE))[:, 0].clone()
        for index in range(prompt_count):
            tokens: list[tuple[int, int, int]] = [
                (round(float(x)), round(float(y)), int(label))
                for (x, y), label in zip(points[index], labels[index], strict=True)
            ]
            corners: dict[int, tuple[int, int]] = {label: (x, y) for x, y, label in tokens}
            if PointLabel.BOX_TOP_LEFT in corners and PointLabel.BOX_BOTTOM_RIGHT in corners:
                (x_min, y_min), (x_max, y_max) = corners[PointLabel.BOX_TOP_LEFT], corners[PointLabel.BOX_BOTTOM_RIGHT]
                logits[index, y_min:y_max, x_min:x_max] = INSIDE_LOGIT
            for x, y, label in tokens:
                if label == PointLabel.POSITIVE:
                    logits[index, max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] = INSIDE_LOGIT
        if self.is_multimask:
            return {
                "masks": logits[None, :, None].repeat(1, 1, 3, 1, 1).numpy(),
                "iou_scores": np.array([[CANDIDATE_SCORES] * prompt_count], dtype=np.float32),
            }
        return {"masks": logits[None, :, None].numpy(), "iou_scores": np.full((1, prompt_count, 1), SINGLE_SCORE)}


class StubProcessor:
    """
    Processor of the stub segmenter, which preprocesses and upscales by itself.
    """

    def save_pretrained(self, save_directory: str) -> object:
        raise NotImplementedError("the stub processor is not saved.")


class StubPromptableSegmenter(MaskDecoderSegmenter[StubProcessor]):
    """
    SAM 2-like segmenter running the stub graphs: the image is stretched over a 16x16 input.
    """

    BACKEND: ClassVar[PromptableBackend] = PromptableBackend.SAM2
    IS_BOX_PADDED: ClassVar[bool] = True

    def __init__(self, settings: PromptableSegmenterSettings) -> None:
        self.calls: StubCalls = StubCalls()
        super().__init__(
            settings,
            MaskDecoderTowers(
                image_encoder=StubImageEncoder(self.calls),
                single_mask_decoder=StubMaskDecoder(self.calls, is_multimask=False),
                multi_mask_decoder=StubMaskDecoder(self.calls, is_multimask=True),
            ),
        )

    @property
    def embedded_batch_sizes(self) -> list[int]:
        return self.calls.embedded_batch_sizes

    @property
    def decoded_prompt_counts(self) -> list[int]:
        return self.calls.decoded_prompt_counts

    @property
    def multimask_flags(self) -> list[bool]:
        return self.calls.multimask_flags

    @property
    def decoded_inputs(self) -> list[dict[str, Array]]:
        return self.calls.decoded_inputs

    @classmethod
    def load_processor(cls, weights_path: str) -> StubProcessor:
        return StubProcessor()

    @classmethod
    def load_modules(cls, weights_path: str) -> MaskDecoderModules:
        raise NotImplementedError("the stub has no modules.")

    def _preprocess(self, images: Sequence[Image.Image]) -> PreprocessedImages:
        original_sizes: torch.Tensor = torch.tensor([[image.height, image.width] for image in images])
        return PreprocessedImages.stretched(torch.zeros(len(images), 3, INPUT_SIZE, INPUT_SIZE), original_sizes)

    def _upscale(self, low_resolution_logits: torch.Tensor, frame: ModelFrame) -> torch.Tensor:
        return functional.interpolate(
            low_resolution_logits[:, None], size=(frame.image_size.height, frame.image_size.width), mode="nearest"
        )[:, 0]


class StubSamSegmenter(StubPromptableSegmenter):
    BACKEND: ClassVar[PromptableBackend] = PromptableBackend.SAM
    IS_BOX_PADDED: ClassVar[bool] = False
