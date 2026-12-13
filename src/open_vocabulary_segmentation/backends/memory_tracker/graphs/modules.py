from dataclasses import dataclass

from inference_engine import TorchRuntime
from transformers import EdgeTamVideoModel

from ...mask_decoder import SegmenterGraphModule
from ..model_types import MemoryTrackerModel
from .mask_decoder_graph import TrackerMaskDecoderGraph
from .memory_attention_graph import MemoryAttentionGraph
from .memory_encoder_graph import MemoryEncoderGraph
from .towers import MemoryTrackerTowers
from .vision_graph import TrackerVisionGraph


@dataclass(frozen=True, eq=False)
class MemoryTrackerModules:
    """
    PyTorch modules of the graphs of a video tracker, wrapping the modules of one video model, before they are run or
    exported.

    Attributes
    ----------
    vision : SegmenterGraphModule | None
        Image encoder; ``None`` for a model without one.
    single_mask_decoder : SegmenterGraphModule
        Mask decoder with the one-mask head.
    multi_mask_decoder : SegmenterGraphModule
        Mask decoder with the three-mask head.
    memory_attention : SegmenterGraphModule
        Memory attention.
    memory_encoder : SegmenterGraphModule
        Memory encoder.
    """

    vision: SegmenterGraphModule | None
    single_mask_decoder: SegmenterGraphModule
    multi_mask_decoder: SegmenterGraphModule
    memory_attention: SegmenterGraphModule
    memory_encoder: SegmenterGraphModule

    @classmethod
    def of(cls, model: MemoryTrackerModel) -> "MemoryTrackerModules":
        """
        Wrap the modules of a video model, before ``MemoryTrackerTowers.install`` replaces them.

        Parameters
        ----------
        model : MemoryTrackerModel
            Loaded video model.

        Returns
        -------
        MemoryTrackerModules
            Modules sharing the weights of ``model``.
        """
        return cls(
            vision=None if model.vision_encoder is None else TrackerVisionGraph(model),
            single_mask_decoder=TrackerMaskDecoderGraph(model.mask_decoder, is_multimask=False),
            multi_mask_decoder=TrackerMaskDecoderGraph(model.mask_decoder, is_multimask=True),
            memory_attention=MemoryAttentionGraph(
                model.memory_attention, is_frame_count_passed=isinstance(model, EdgeTamVideoModel)
            ),
            memory_encoder=MemoryEncoderGraph(model.memory_encoder),
        )

    def to_towers(self, runtime: TorchRuntime) -> MemoryTrackerTowers:
        """
        Run the modules with PyTorch, moving and casting them in place.

        Parameters
        ----------
        runtime : TorchRuntime
            Device and precision to run on.

        Returns
        -------
        MemoryTrackerTowers
            Towers backed by ``TorchGraphRuntime``.
        """
        return MemoryTrackerTowers(
            vision=None if self.vision is None else self.vision.to_graph(runtime),
            single_mask_decoder=self.single_mask_decoder.to_graph(runtime),
            multi_mask_decoder=self.multi_mask_decoder.to_graph(runtime),
            memory_attention=self.memory_attention.to_graph(runtime),
            memory_encoder=self.memory_encoder.to_graph(runtime),
        )
