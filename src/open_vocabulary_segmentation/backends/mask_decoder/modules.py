from dataclasses import dataclass

from inference_engine import TorchGraphRuntime, TorchRuntime

from .graph_module import SegmenterGraphModule
from .towers import MaskDecoderTowers


@dataclass(frozen=True, eq=False)
class MaskDecoderModules:
    """
    PyTorch modules of the graphs of a SAM-family checkpoint, loaded in float32 on the CPU, before they are run or
    exported.

    Attributes
    ----------
    image_encoder : SegmenterGraphModule
        Image encoder.
    single_mask_decoder : SegmenterGraphModule
        Prompt encoder and mask decoder with the one-mask head.
    multi_mask_decoder : SegmenterGraphModule
        Prompt encoder and mask decoder with the three-mask head.
    """

    image_encoder: SegmenterGraphModule
    single_mask_decoder: SegmenterGraphModule
    multi_mask_decoder: SegmenterGraphModule

    def to_towers(self, runtime: TorchRuntime) -> MaskDecoderTowers:
        """
        Run the modules with PyTorch, moving and casting them in place.

        Parameters
        ----------
        runtime : TorchRuntime
            Device and precision to run on.

        Returns
        -------
        MaskDecoderTowers
            Towers backed by ``TorchGraphRuntime``.
        """
        return MaskDecoderTowers(
            image_encoder=self._graph(self.image_encoder, runtime),
            single_mask_decoder=self._graph(self.single_mask_decoder, runtime),
            multi_mask_decoder=self._graph(self.multi_mask_decoder, runtime),
        )

    @staticmethod
    def _graph(module: SegmenterGraphModule, runtime: TorchRuntime) -> TorchGraphRuntime:
        return TorchGraphRuntime(module, runtime, module.input_names, module.output_names)
