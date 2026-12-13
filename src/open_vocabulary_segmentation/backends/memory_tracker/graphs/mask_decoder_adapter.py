import torch
from inference_engine import GraphRuntime

from .graph_adapter import GraphAdapter


class MaskDecoderAdapter(GraphAdapter):
    """
    Stands in for the mask decoder of a video model, running the graph of the requested mask head.

    The adapter keeps ``conv_s0`` and ``conv_s1`` of the decoder, which project the high-resolution maps in the
    model's ``get_image_features``.
    """

    def __init__(
        self,
        single_mask_decoder: GraphRuntime,
        multi_mask_decoder: GraphRuntime,
        conv_s0: torch.nn.Module,
        conv_s1: torch.nn.Module,
    ) -> None:
        """
        Parameters
        ----------
        single_mask_decoder, multi_mask_decoder : GraphRuntime
            Graphs of ``TrackerMaskDecoderGraph`` with the one-mask and the three-mask head.
        conv_s0, conv_s1 : torch.nn.Module
            Projections of the high-resolution maps of the replaced decoder.
        """
        super().__init__()
        self._single_mask_decoder: GraphRuntime = single_mask_decoder
        self._multi_mask_decoder: GraphRuntime = multi_mask_decoder
        self.conv_s0: torch.nn.Module = conv_s0
        self.conv_s1: torch.nn.Module = conv_s1

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_positional_embeddings: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        multimask_output: bool,
        high_resolution_features: list[torch.Tensor],
        attention_similarity: torch.Tensor | None = None,
        target_embedding: torch.Tensor | None = None,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Decode the masks of the objects of a frame.

        Parameters
        ----------
        image_embeddings, image_positional_embeddings, sparse_prompt_embeddings, dense_prompt_embeddings : torch.Tensor
            Inputs of ``TrackerMaskDecoderGraph``.
        multimask_output : bool
            Whether to run the three-mask head.
        high_resolution_features : list[torch.Tensor]
            The two projected high-resolution maps.
        attention_similarity, target_embedding : torch.Tensor | None, optional
            Personalization inputs, which video tracking does not use.
        **kwargs : object
            Options of the decoder, which a graph does not take.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            Mask logits, predicted IoU, output tokens and object score logits.

        Raises
        ------
        ValueError
            If personalization inputs are given, or not two high-resolution maps.
        """
        if attention_similarity is not None or target_embedding is not None:
            raise ValueError("the mask decoder graph of a tracker takes no personalization inputs.")
        if len(high_resolution_features) != 2:
            raise ValueError(f"expected 2 high-resolution maps. got {len(high_resolution_features)}")
        graph: GraphRuntime = self._multi_mask_decoder if multimask_output else self._single_mask_decoder
        outputs: dict[str, torch.Tensor] = self.run(
            graph,
            {
                "image_embeddings": image_embeddings,
                "image_positional_embeddings": image_positional_embeddings,
                "sparse_prompt_embeddings": sparse_prompt_embeddings,
                "dense_prompt_embeddings": dense_prompt_embeddings,
                "high_resolution_features_0": high_resolution_features[0],
                "high_resolution_features_1": high_resolution_features[1],
            },
            image_embeddings,
        )
        return outputs["masks"], outputs["iou_scores"], outputs["object_tokens"], outputs["object_score_logits"]
