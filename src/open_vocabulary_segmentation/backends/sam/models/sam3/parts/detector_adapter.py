import torch
from inference_engine import ModelRuntime
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.sam3.modeling_sam3 import Sam3ImageSegmentationOutput

from ....memory_tracker.parts import RuntimeAdapter
from .detector import Sam3DetectorModule
from .vision import Sam3VisionModule


class DetectorAdapter(RuntimeAdapter):
    """
    Stands in for the SAM 3 detector of a video model: ``get_vision_features`` runs the vision part, and a call runs
    the detector part on those features and a prompt row.

    The prompt rows are ``PromptEncoding`` rows the session gives the video model as text embeddings, so the detector
    never encodes text itself; the CLS token of the frame is put at the end of each row. The video model hands the
    features on without reading them, so they are the named outputs of the vision part instead of a vision encoder
    output.
    """

    def __init__(self, vision: ModelRuntime, detector: ModelRuntime) -> None:
        """
        Parameters
        ----------
        vision : ModelRuntime
            Part of ``Sam3VideoVisionModule``.
        detector : ModelRuntime
            Part of ``Sam3DetectorModule``.
        """
        super().__init__()
        self._vision: ModelRuntime = vision
        self._detector: ModelRuntime = detector

    def get_vision_features(self, pixel_values: torch.Tensor, **kwargs: object) -> dict[str, torch.Tensor]:
        """
        Encode a mini-batch of frames for the detector and the tracker.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Preprocessed frames, shape (B, 3, S, S).
        **kwargs : object
            Options of the encoder, which a part does not take.

        Returns
        -------
        dict[str, torch.Tensor]
            Outputs of the vision part by name.
        """
        return self.run(self._vision, {"pixel_values": pixel_values}, pixel_values)

    def get_text_features(self, **kwargs: object) -> None:
        """
        Refuse to encode text: the session gives every prompt row.

        Parameters
        ----------
        **kwargs : object
            Text inputs.

        Raises
        ------
        RuntimeError
            Always.
        """
        raise RuntimeError("the detector part takes prompt rows; encode prompts with PromptEncoder.")

    def forward(
        self,
        vision_embeds: dict[str, torch.Tensor],
        text_embeds: BaseModelOutputWithPooling,
        attention_mask: torch.Tensor,
        **kwargs: object,
    ) -> Sam3ImageSegmentationOutput:
        """
        Detect and mask the instances of a prompt row on frames.

        Parameters
        ----------
        vision_embeds : dict[str, torch.Tensor]
            Features of ``get_vision_features``.
        text_embeds : BaseModelOutputWithPooling
            Prompt row, its tokens as ``pooler_output``, shape (B, T, D).
        attention_mask : torch.Tensor
            ``1`` for valid tokens, shape (B, T).
        **kwargs : object
            Options of the detector, which a part does not take.

        Returns
        -------
        Sam3ImageSegmentationOutput
            Outputs of the detector part.

        Raises
        ------
        TypeError
            If the prompt row has no tokens.
        """
        prompt_features: torch.Tensor | None = text_embeds.pooler_output
        if prompt_features is None:
            raise TypeError("the prompt row has no tokens as pooler_output.")
        cls_token: torch.Tensor = vision_embeds[Sam3VisionModule.CLS_TOKEN_NAME].to(prompt_features)
        inputs: dict[str, torch.Tensor] = {
            **vision_embeds,
            "prompt_features": torch.cat([prompt_features, cls_token], dim=1),
            "prompt_mask": torch.cat([attention_mask, attention_mask.new_ones(cls_token.shape[:2])], dim=1),
        }
        return Sam3DetectorModule.model_output(
            self.run(self._detector, self._detector.select_inputs(inputs), prompt_features)
        )
