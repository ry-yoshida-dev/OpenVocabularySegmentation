from dataclasses import dataclass

from inference_engine import ModelRuntime, TorchDevicePlacement

from ....parts import ModelParts, SegmenterModule
from ..model_outputs import Sam3ConceptModel
from .detector import Sam3DetectorModule
from .geometry import Sam3GeometryModule
from .text import Sam3TextModule
from .vision import Sam3VisionModule


@dataclass(frozen=True, eq=False)
class Sam3ConceptParts[PartT: SegmenterModule | ModelRuntime](ModelParts[PartT]):
    """
    Parts of SAM 3 concept segmentation.

    Attributes
    ----------
    vision : PartT
        Takes ``pixel_values`` and returns the outputs of ``Sam3VisionModule``, and maybe others.
    text : PartT
        Takes ``input_ids`` and ``attention_mask`` and returns ``text_features``.
    geometry : PartT
        Takes the boxes of one image and its features, and returns its geometry tokens and their mask.
    detector : PartT
        Takes the image features and one prompt row per image, and returns the outputs of ``Sam3DetectorModule``.

    Raises
    ------
    ValueError
        If the vision encoder returns no CLS token, or the geometry encoder or the detector takes an input that is
        neither its own (boxes, prompt rows) nor returned by the vision encoder.
    """

    vision: PartT
    text: PartT
    geometry: PartT
    detector: PartT

    def __post_init__(self) -> None:
        if Sam3VisionModule.CLS_TOKEN_NAME not in self.vision.output_names:
            raise ValueError(
                f"the vision encoder must return {Sam3VisionModule.CLS_TOKEN_NAME}; export the checkpoint again if its "
                + "export was made without it."
            )
        for name, part, own_names in (
            ("geometry encoder", self.geometry, Sam3GeometryModule.BOX_INPUT_NAMES),
            ("detector", self.detector, Sam3DetectorModule.PROMPT_INPUT_NAMES),
        ):
            missing: set[str] = set(part.input_names) - set(own_names) - set(self.vision.output_names)
            if missing:
                raise ValueError(
                    f"the vision encoder must return every feature the {name} takes. missing {sorted(missing)}"
                )

    @staticmethod
    def modules_of(model: Sam3ConceptModel) -> "Sam3ConceptParts[SegmenterModule]":
        """
        Wrap the parts of a detector.

        Parameters
        ----------
        model : Sam3ConceptModel
            Loaded SAM 3 detector.

        Returns
        -------
        Sam3ConceptParts[SegmenterModule]
            Modules sharing the weights of ``model``.
        """
        return Sam3ConceptParts[SegmenterModule](
            vision=Sam3VisionModule(model),
            text=Sam3TextModule(model),
            geometry=Sam3GeometryModule(model),
            detector=Sam3DetectorModule(model),
        )

    def to_runtime(
        self: "Sam3ConceptParts[SegmenterModule]", device_placement: TorchDevicePlacement
    ) -> "Sam3ConceptParts[ModelRuntime]":
        """
        Run the modules with PyTorch, moving and casting them in place.

        Parameters
        ----------
        device_placement : TorchDevicePlacement
            Device and precision to run on.

        Returns
        -------
        Sam3ConceptParts[ModelRuntime]
            Parts run by PyTorch.
        """
        return Sam3ConceptParts(
            **{role: module.to_runtime(device_placement) for role, module in self.by_role().items()}
        )
