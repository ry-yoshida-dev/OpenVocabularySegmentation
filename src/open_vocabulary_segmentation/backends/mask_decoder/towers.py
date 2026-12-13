from dataclasses import dataclass

from inference_engine import GraphRuntime


@dataclass(frozen=True, eq=False)
class MaskDecoderTowers:
    """
    Graphs a SAM-family segmenter runs, by any runtime.

    Attributes
    ----------
    image_encoder : GraphRuntime
        Takes ``pixel_values`` and returns the image features, the main embedding last.
    single_mask_decoder : GraphRuntime
        Takes the image features of one image and ``PromptArrays``, and returns ``masks`` and ``iou_scores`` of the
        one-mask head.
    multi_mask_decoder : GraphRuntime
        Same as ``single_mask_decoder`` with the three-mask head.

    Raises
    ------
    ValueError
        If a decoder does not take every image feature.
    """

    image_encoder: GraphRuntime
    single_mask_decoder: GraphRuntime
    multi_mask_decoder: GraphRuntime

    def __post_init__(self) -> None:
        for decoder in (self.single_mask_decoder, self.multi_mask_decoder):
            missing: set[str] = set(self.image_encoder.output_names) - set(decoder.input_names)
            if missing:
                raise ValueError(f"the mask decoders must take every image feature. missing {sorted(missing)}")

    def mask_decoder(self, is_multimask: bool) -> GraphRuntime:
        """
        Decoder of a mask head.

        Parameters
        ----------
        is_multimask : bool
            Whether to use the three-mask head.

        Returns
        -------
        GraphRuntime
            ``multi_mask_decoder`` or ``single_mask_decoder``.
        """
        return self.multi_mask_decoder if is_multimask else self.single_mask_decoder
