from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from image_container import BinaryImage
from inference_engine import Array

from ...array_types import Float32Array, FloatArray, IntArray
from ...object_prompt import MaskLogits, MaskPrompt, ObjectAppearance, ObjectPrompt
from ...promptable import ModelFrame
from .appearance_guidance import AppearanceGuidance
from .point_label import PointLabel
from .prompt_signature import PromptSignature


@dataclass(frozen=True, eq=False)
class PromptArrays:
    """
    Object prompts of one signature in the model input frame, as the inputs of a mask decoder graph.

    Every input is always present, so one graph serves every signature: points, box corners and padding tokens form
    one token sequence told apart by ``PointLabel``, a missing mask is a zero mask with ``has_mask`` 0, and a missing
    appearance is a zero attention bias and a zero target embedding, which change no logit.

    Attributes
    ----------
    points : Float32Array
        Token coordinates, shape (1, N, T, 2).
    labels : IntArray
        ``PointLabel`` of every token, shape (1, N, T).
    mask_input : Float32Array
        Mask logits of the single prompt of a mask signature, or zeros, shape (1, 1, h, w).
    has_mask : Float32Array
        1 when ``mask_input`` is a prompt, else 0, shape (1,).
    attention_similarity : Float32Array
        Cross-attention bias of each prompt's appearance, or zeros, shape (N, 1, 1, h * w) over the main embedding.
    target_embedding : Float32Array
        Appearance embedding added to each prompt's tokens, or zeros, shape (1, N, 1, C).
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]] = (
        "points",
        "labels",
        "mask_input",
        "has_mask",
        "attention_similarity",
        "target_embedding",
    )

    points: Float32Array
    labels: IntArray
    mask_input: Float32Array
    has_mask: Float32Array
    attention_similarity: Float32Array
    target_embedding: Float32Array

    @classmethod
    def build(
        cls,
        prompts: Sequence[ObjectPrompt],
        frame: ModelFrame,
        mask_input_size: int,
        image_embedding: torch.Tensor,
        is_box_padded: bool,
    ) -> "PromptArrays":
        """
        Map prompts of one signature into the model input frame.

        The tokens of a prompt are its points (or one ``NOT_A_POINT`` stand-in without points and box), then the two
        corners of its box, then a ``NOT_A_POINT`` padding token when it has no box or ``is_box_padded``, as the
        prompt encoders of the ``transformers`` models lay them out.

        Parameters
        ----------
        prompts : Sequence[ObjectPrompt]
            Prompts sharing one ``PromptSignature``, validated for the image.
        frame : ModelFrame
            Placement of the image inside the model input.
        mask_input_size : int
            Side of the model's mask prompt.
        image_embedding : torch.Tensor
            Main embedding of the image, shape (1, C, h, w), compared with the appearances of the prompts.
        is_box_padded : bool
            Whether a padding token follows the corners of a box (SAM 2, SAM 3 tracker, EdgeTAM) or not (SAM).

        Raises
        ------
        ValueError
            If there is no prompt, the prompts have different signatures, a mask signature holds several prompts,
            mask logits have another resolution than the model's mask prompt, or an appearance has another channel
            count than the embedding.

        Returns
        -------
        PromptArrays
            Decoder inputs on the CPU.
        """
        if not prompts:
            raise ValueError("at least one prompt is needed.")
        signature: PromptSignature = PromptSignature.of(prompts[0])
        if any(PromptSignature.of(prompt) != signature for prompt in prompts):
            raise ValueError("prompts decoded together must share one signature.")
        prompt_count: int = len(prompts)
        token_xy: list[FloatArray] = []
        token_labels: list[IntArray] = []
        if signature.point_count:
            token_xy.append(np.stack([frame.to_model_xy(prompt.point_xy) for prompt in prompts]))
            token_labels.append(
                np.stack(
                    [
                        np.where(prompt.is_point_positive, PointLabel.POSITIVE, PointLabel.NEGATIVE).astype(np.int64)
                        for prompt in prompts
                    ]
                )
            )
        elif not signature.is_box_given:
            token_xy.append(np.zeros((prompt_count, 1, 2)))
            token_labels.append(np.full((prompt_count, 1), int(PointLabel.NOT_A_POINT), dtype=np.int64))
        if signature.is_box_given:
            xyxy: FloatArray = np.stack([frame.to_model_xyxy(cls._xyxy_of(prompt)) for prompt in prompts])
            token_xy.append(xyxy.reshape(prompt_count, 2, 2))
            token_labels.append(
                np.tile(
                    np.array([PointLabel.BOX_TOP_LEFT, PointLabel.BOX_BOTTOM_RIGHT], dtype=np.int64), (prompt_count, 1)
                )
            )
        if is_box_padded or not signature.is_box_given:
            token_xy.append(np.zeros((prompt_count, 1, 2)))
            token_labels.append(np.full((prompt_count, 1), int(PointLabel.NOT_A_POINT), dtype=np.int64))
        mask_input: Float32Array = np.zeros((1, 1, mask_input_size, mask_input_size), dtype=np.float32)
        if signature.is_mask_given:
            if prompt_count != 1:
                raise ValueError(f"prompts with a mask are decoded one at a time. got {prompt_count}")
            mask_input = cls._mask_logits_of(cls._mask_of(prompts[0]), frame, mask_input_size)[None, None]
        channel_count: int = int(image_embedding.shape[1])
        location_count: int = int(image_embedding.shape[2] * image_embedding.shape[3])
        attention_similarity: Float32Array = np.zeros((prompt_count, 1, 1, location_count), dtype=np.float32)
        target_embedding: Float32Array = np.zeros((1, prompt_count, 1, channel_count), dtype=np.float32)
        if signature.is_appearance_given:
            guidance: AppearanceGuidance = AppearanceGuidance.build(
                [cls._appearance_of(prompt) for prompt in prompts], image_embedding
            )
            attention_similarity = guidance.attention_similarity.cpu().numpy().astype(np.float32)
            target_embedding = guidance.target_embedding.cpu().numpy().astype(np.float32)
        return cls(
            points=np.concatenate(token_xy, axis=1)[None].astype(np.float32),
            labels=np.concatenate(token_labels, axis=1)[None],
            mask_input=mask_input.astype(np.float32),
            has_mask=np.array([1.0 if signature.is_mask_given else 0.0], dtype=np.float32),
            attention_similarity=attention_similarity,
            target_embedding=target_embedding,
        )

    @property
    def prompt_count(self) -> int:
        """
        Number of prompts decoded together.

        Returns
        -------
        int
            N.
        """
        return int(self.labels.shape[1])

    @property
    def inputs(self) -> dict[str, Array]:
        """
        The arrays by their decoder input name.

        Returns
        -------
        dict[str, Array]
            Every input of ``INPUT_NAMES``.
        """
        return {
            "points": self.points,
            "labels": self.labels,
            "mask_input": self.mask_input,
            "has_mask": self.has_mask,
            "attention_similarity": self.attention_similarity,
            "target_embedding": self.target_embedding,
        }

    @staticmethod
    def _xyxy_of(prompt: ObjectPrompt) -> FloatArray:
        xyxy: FloatArray | None = prompt.xyxy
        if xyxy is None:
            raise ValueError("every prompt of a box signature needs a box.")
        return xyxy

    @staticmethod
    def _mask_of(prompt: ObjectPrompt) -> MaskPrompt:
        if prompt.mask is None:
            raise ValueError("every prompt of a mask signature needs a mask.")
        return prompt.mask

    @staticmethod
    def _appearance_of(prompt: ObjectPrompt) -> ObjectAppearance:
        if prompt.appearance is None:
            raise ValueError("every prompt of an appearance signature needs an appearance.")
        return prompt.appearance

    @staticmethod
    def _mask_logits_of(mask: MaskPrompt, frame: ModelFrame, mask_input_size: int) -> Float32Array:
        match mask:
            case MaskLogits(logits=logits):
                if logits.shape != (mask_input_size, mask_input_size):
                    raise ValueError(
                        f"mask logits must have shape ({mask_input_size}, {mask_input_size}). got {logits.shape}"
                    )
                return logits
            case BinaryImage(value=value):
                return frame.to_mask_logits(np.asarray(value, dtype=np.bool_), mask_input_size)
