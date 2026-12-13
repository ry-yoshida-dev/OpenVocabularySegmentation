from dataclasses import dataclass

from inference_engine import GraphRuntime

from ..model_types import MemoryTrackerModel
from .image_features_adapter import ImageFeaturesAdapter
from .mask_decoder_adapter import MaskDecoderAdapter
from .memory_attention_adapter import MemoryAttentionAdapter
from .memory_encoder_adapter import MemoryEncoderAdapter
from .vision_graph import TrackerVisionGraph


@dataclass(frozen=True, eq=False)
class MemoryTrackerTowers:
    """
    Graphs a video tracker runs, by any runtime, in place of the image encoder, mask decoder, memory attention and
    memory encoder of its ``transformers`` model.

    The model keeps everything else: the session, the choice of memory frames and pointers, their temporal encoding,
    the prompt encoder and the small heads, so the tracking logic is the model's own.

    Attributes
    ----------
    vision : GraphRuntime | None
        ``TrackerVisionGraph``; ``None`` for a model without an image encoder, whose features are given to it (the
        tracker of SAM 3 video).
    single_mask_decoder : GraphRuntime
        ``TrackerMaskDecoderGraph`` with the one-mask head.
    multi_mask_decoder : GraphRuntime
        ``TrackerMaskDecoderGraph`` with the three-mask head.
    memory_attention : GraphRuntime
        ``MemoryAttentionGraph``.
    memory_encoder : GraphRuntime
        ``MemoryEncoderGraph``.

    Raises
    ------
    ValueError
        If the vision graph does not return every image feature the tracker reads.
    """

    vision: GraphRuntime | None
    single_mask_decoder: GraphRuntime
    multi_mask_decoder: GraphRuntime
    memory_attention: GraphRuntime
    memory_encoder: GraphRuntime

    def __post_init__(self) -> None:
        if self.vision is None:
            return
        missing: set[str] = set(TrackerVisionGraph.OUTPUT_NAMES) - set(self.vision.output_names)
        if missing:
            raise ValueError(f"the vision graph must return every image feature. missing {sorted(missing)}")

    def install(self, model: MemoryTrackerModel) -> None:
        """
        Make a video model run these graphs, replacing its modules in place.

        Parameters
        ----------
        model : MemoryTrackerModel
            Loaded video model; its replaced modules are no longer registered in it, and the graphs of
            ``MemoryTrackerModules.of`` the same model keep using them.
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
