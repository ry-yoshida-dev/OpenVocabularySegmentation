import torch
from inference_engine import GraphRuntime
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.sam3.modeling_sam3 import Sam3ImageSegmentationOutput

from ...memory_tracker.graphs import GraphAdapter
from .detector_graph import Sam3DetectorGraph
from .video_features import Sam3VideoFeatures


class DetectorAdapter(GraphAdapter):
    """
    Stands in for the SAM 3 detector of a video model: ``get_vision_features`` runs the vision graph, and a call runs
    the detector graph on those features and a prompt row.

    The prompt rows are ``PromptEncoding`` rows the session gives the video model as text embeddings, so the detector
    never encodes text itself.
    """

    def __init__(self, vision: GraphRuntime, detector: GraphRuntime) -> None:
        """
        Parameters
        ----------
        vision : GraphRuntime
            Graph of ``Sam3VideoVisionGraph``.
        detector : GraphRuntime
            Graph of ``Sam3DetectorGraph``.
        """
        super().__init__()
        self._vision: GraphRuntime = vision
        self._detector: GraphRuntime = detector

    def get_vision_features(self, pixel_values: torch.Tensor, **kwargs: object) -> Sam3VideoFeatures:
        """
        Encode a mini-batch of frames for the detector and the tracker.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Preprocessed frames, shape (B, 3, S, S).
        **kwargs : object
            Options of the encoder, which a graph does not take.

        Returns
        -------
        Sam3VideoFeatures
            Outputs of the vision graph.
        """
        return Sam3VideoFeatures(self.run(self._vision, {"pixel_values": pixel_values}, pixel_values))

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
        raise RuntimeError("the detector graph takes prompt rows; encode prompts with PromptEncoder.")

    def forward(
        self,
        vision_embeds: Sam3VideoFeatures,
        text_embeds: BaseModelOutputWithPooling,
        attention_mask: torch.Tensor,
        **kwargs: object,
    ) -> Sam3ImageSegmentationOutput:
        """
        Detect and mask the instances of a prompt row on frames.

        Parameters
        ----------
        vision_embeds : Sam3VideoFeatures
            Features of ``get_vision_features``.
        text_embeds : BaseModelOutputWithPooling
            Prompt row, its tokens as ``pooler_output``, shape (B, T, D).
        attention_mask : torch.Tensor
            ``1`` for valid tokens, shape (B, T).
        **kwargs : object
            Options of the detector, which a graph does not take.

        Returns
        -------
        Sam3ImageSegmentationOutput
            Outputs of the detector graph.

        Raises
        ------
        TypeError
            If the prompt row has no tokens.
        """
        prompt_features: torch.Tensor | None = text_embeds.pooler_output
        if prompt_features is None:
            raise TypeError("the prompt row has no tokens as pooler_output.")
        inputs: dict[str, torch.Tensor] = {
            **vision_embeds.outputs,
            "prompt_features": prompt_features,
            "prompt_mask": attention_mask,
        }
        return Sam3DetectorGraph.model_output(
            self.run(self._detector, self._detector.select_inputs(inputs), prompt_features)
        )
