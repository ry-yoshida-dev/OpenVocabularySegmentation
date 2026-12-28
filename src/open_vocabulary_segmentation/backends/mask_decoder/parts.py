from dataclasses import dataclass

from inference_engine import ModelRuntime, TorchDevicePlacement

from ..parts import ModelParts, SegmenterModule


@dataclass(frozen=True, eq=False)
class MaskDecoderParts[PartT: SegmenterModule | ModelRuntime](ModelParts[PartT]):
    """
    Parts of a SAM-family segmenter.

    Attributes
    ----------
    image_encoder : PartT
        Takes ``pixel_values`` and returns the image features, the main embedding last.
    single_mask_decoder : PartT
        Takes the image features of one image and ``PromptArrays``, and returns ``masks`` and ``iou_scores`` of the
        one-mask head.
    multi_mask_decoder : PartT
        Same as ``single_mask_decoder`` with the three-mask head.

    Raises
    ------
    ValueError
        If a decoder does not take every image feature.
    """

    image_encoder: PartT
    single_mask_decoder: PartT
    multi_mask_decoder: PartT

    def __post_init__(self) -> None:
        for decoder in (self.single_mask_decoder, self.multi_mask_decoder):
            missing: set[str] = set(self.image_encoder.output_names) - set(decoder.input_names)
            if missing:
                raise ValueError(f"the mask decoders must take every image feature. missing {sorted(missing)}")

    def to_runtime(
        self: "MaskDecoderParts[SegmenterModule]", device_placement: TorchDevicePlacement
    ) -> "MaskDecoderParts[ModelRuntime]":
        """
        Run the modules with PyTorch, moving and casting them in place.

        Parameters
        ----------
        device_placement : TorchDevicePlacement
            Device and precision to run on.

        Returns
        -------
        MaskDecoderParts[ModelRuntime]
            Parts run by PyTorch.
        """
        return MaskDecoderParts(
            **{role: module.to_runtime(device_placement) for role, module in self.by_role().items()}
        )
