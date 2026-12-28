from dataclasses import dataclass

from inference_engine import ModelRuntime, TorchDevicePlacement
from transformers import EdgeTamVideoModel

from ...parts import ModelParts, SegmenterModule
from ..model_types import MemoryTrackerModel
from .attention import MemoryAttentionModule
from .attention_adapter import MemoryAttentionAdapter
from .encoder import MemoryEncoderModule
from .encoder_adapter import MemoryEncoderAdapter
from .image_features_adapter import ImageFeaturesAdapter
from .mask_decoder import TrackerMaskDecoderModule
from .mask_decoder_adapter import MaskDecoderAdapter
from .vision import TrackerVisionModule


@dataclass(frozen=True, eq=False)
class MemoryTrackerParts[PartT: SegmenterModule | ModelRuntime](ModelParts[PartT]):
    """
    Parts of a video tracker, run in place of the image encoder, mask decoder, memory attention and memory encoder of
    its ``transformers`` model.

    The model keeps everything else: the session, the choice of memory frames and pointers, their temporal encoding,
    the prompt encoder and the small heads, so the tracking logic is the model's own.

    Attributes
    ----------
    vision : PartT | None
        ``TrackerVisionModule``; ``None`` for a model without an image encoder, whose features are given to it (the
        tracker of SAM 3 video).
    single_mask_decoder : PartT
        ``TrackerMaskDecoderModule`` with the one-mask head.
    multi_mask_decoder : PartT
        ``TrackerMaskDecoderModule`` with the three-mask head.
    memory_attention : PartT
        ``MemoryAttentionModule``.
    memory_encoder : PartT
        ``MemoryEncoderModule``.

    Raises
    ------
    ValueError
        If the vision part does not return every image feature the tracker reads.
    """

    vision: PartT | None
    single_mask_decoder: PartT
    multi_mask_decoder: PartT
    memory_attention: PartT
    memory_encoder: PartT

    def __post_init__(self) -> None:
        if self.vision is None:
            return
        missing: set[str] = set(TrackerVisionModule.OUTPUT_NAMES) - set(self.vision.output_names)
        if missing:
            raise ValueError(f"the vision part must return every image feature. missing {sorted(missing)}")

    @staticmethod
    def modules_of(model: MemoryTrackerModel) -> "MemoryTrackerParts[SegmenterModule]":
        """
        Wrap the modules of a video model, before ``install`` replaces them.

        Parameters
        ----------
        model : MemoryTrackerModel
            Loaded video model.

        Returns
        -------
        MemoryTrackerParts[SegmenterModule]
            Modules sharing the weights of ``model``.
        """
        return MemoryTrackerParts[SegmenterModule](
            vision=None if model.vision_encoder is None else TrackerVisionModule(model),
            single_mask_decoder=TrackerMaskDecoderModule(model.mask_decoder, is_multimask=False),
            multi_mask_decoder=TrackerMaskDecoderModule(model.mask_decoder, is_multimask=True),
            memory_attention=MemoryAttentionModule(
                model.memory_attention, is_frame_count_passed=isinstance(model, EdgeTamVideoModel)
            ),
            memory_encoder=MemoryEncoderModule(model.memory_encoder),
        )

    def to_runtime(
        self: "MemoryTrackerParts[SegmenterModule]", device_placement: TorchDevicePlacement
    ) -> "MemoryTrackerParts[ModelRuntime]":
        """
        Run the modules with PyTorch, moving and casting them in place.

        Parameters
        ----------
        device_placement : TorchDevicePlacement
            Device and precision to run on.

        Returns
        -------
        MemoryTrackerParts[ModelRuntime]
            Parts run by PyTorch.
        """
        return MemoryTrackerParts(
            vision=None if self.vision is None else self.vision.to_runtime(device_placement),
            single_mask_decoder=self.single_mask_decoder.to_runtime(device_placement),
            multi_mask_decoder=self.multi_mask_decoder.to_runtime(device_placement),
            memory_attention=self.memory_attention.to_runtime(device_placement),
            memory_encoder=self.memory_encoder.to_runtime(device_placement),
        )

    def install(self: "MemoryTrackerParts[ModelRuntime]", model: MemoryTrackerModel) -> None:
        """
        Make a video model run these parts, replacing its modules in place.

        Parameters
        ----------
        model : MemoryTrackerModel
            Loaded video model; its replaced modules are no longer registered in it, and the parts made from
            ``modules_of`` the same model keep using them.
        """
        decoder = model.mask_decoder
        # The adapters take the call signatures of the modules and method they replace, not their types.
        adapters: dict[str, object] = {
            "mask_decoder": MaskDecoderAdapter(
                self.single_mask_decoder, self.multi_mask_decoder, decoder.conv_s0, decoder.conv_s1
            ),
            "memory_attention": MemoryAttentionAdapter(self.memory_attention),
            "memory_encoder": MemoryEncoderAdapter(self.memory_encoder),
        }
        if self.vision is not None:
            adapters["get_image_features"] = ImageFeaturesAdapter(self.vision)
        for name, adapter in adapters.items():
            setattr(model, name, adapter)
