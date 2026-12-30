from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Self

import torch
from image_tools import ImageSize
from inference_engine import Device, ModelRuntime, TorchDevicePlacement
from PIL import Image
from transformers import (
    EdgeTamVideoModel,
    PreTrainedConfig,
    Sam2VideoModel,
    Sam2VideoProcessor,
    Sam3TrackerVideoModel,
    Sam3TrackerVideoProcessor,
)

from ....backends import ObjectTrackerBackend
from ....loading.checkpoint import Checkpoint
from ....preprocessing import VideoFrameConverter
from ....video.object_tracking import (
    ObjectTracker,
    ObjectTrackerSettings,
    ObjectTrackingParameters,
    ObjectTrackingSession,
)
from .model_types import MemoryInferenceSession, MemoryTrackerModel, MemoryTrackerProcessor
from .parts import MemoryTrackerParts
from .session import MemoryTrackingSession


@dataclass(eq=False)
class MemoryObjectTracker(ObjectTracker):
    """
    Video object tracker with a memory of past frames: SAM 2 / SAM 2.1 (``Sam2VideoModel``), the SAM 3 tracker
    (``Sam3TrackerVideoModel``) and EdgeTAM (``EdgeTamVideoModel``).

    The SAM 2 and EdgeTAM checkpoints are video checkpoints driven by the SAM 2 video processor; the SAM 3 tracker
    loads from the SAM 3 checkpoint (``sam3_video``), whose detector weights it ignores. ``ObjectTrackingParameters``
    override the mask head and memory selection in the configuration of the loaded model, which the model reads on
    every frame; a point count range left empty by mixing an override with the checkpoint value is rejected.

    The image encoder, mask decoder, memory attention and memory encoder of the model run as parts
    (``MemoryTrackerParts``); the model keeps the session and the tracking logic.

    Attributes
    ----------
    settings : ObjectTrackerSettings
        Session options and parameter overrides, which are applied to ``model``.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    model : MemoryTrackerModel
        Video model prepared by ``device_placement``, with its parts installed.
    processor : MemoryTrackerProcessor
        Processor of the checkpoint of the model.
    device_placement : TorchDevicePlacement
        Device and dtype the model runs with outside its parts.

    Raises
    ------
    ValueError
        If the multimask point count range of the overrides and the model is empty.
    """

    ALL_CONDITIONING_FRAMES: ClassVar[int] = -1

    model: MemoryTrackerModel
    processor: MemoryTrackerProcessor
    device_placement: TorchDevicePlacement

    def __post_init__(self) -> None:
        self._apply(self.settings.parameters)

    @classmethod
    def from_checkpoint(cls, settings: ObjectTrackerSettings, checkpoint: Checkpoint) -> Self:
        """
        Load the model of a checkpoint and run its own modules as parts with PyTorch.

        Parameters
        ----------
        settings : ObjectTrackerSettings
            Device, precision and parameter overrides.
        checkpoint : Checkpoint
            Checkpoint of ``settings.weights``.

        Returns
        -------
        Self
            Loaded tracker.

        Raises
        ------
        ValueError
            If the checkpoint has another architecture, or the overrides do not fit the checkpoint.
        """
        device_placement: TorchDevicePlacement = TorchDevicePlacement(
            settings.execution.device, settings.execution.precision
        )
        model, processor = cls.load_model(settings.backend, checkpoint)
        device_placement.prepare_model(model)
        parts: MemoryTrackerParts[ModelRuntime] = MemoryTrackerParts.modules_of(model).to_runtime(device_placement)
        parts.install(model)
        return cls(
            settings=settings,
            license=checkpoint.license,
            model=model,
            processor=processor,
            device_placement=device_placement,
        )

    @staticmethod
    def load_model(
        backend: ObjectTrackerBackend, checkpoint: Checkpoint
    ) -> tuple[MemoryTrackerModel, MemoryTrackerProcessor]:
        """
        Check the checkpoint and load the ``transformers`` video model and its processor, in float32 on the CPU.

        Parameters
        ----------
        backend : ObjectTrackerBackend
            Model family.
        checkpoint : Checkpoint
            Checkpoint to load.

        Returns
        -------
        tuple[MemoryTrackerModel, MemoryTrackerProcessor]
            Video model with its own modules, and its processor.

        Raises
        ------
        ValueError
            If the checkpoint is not one of the backend's model types, or one of SAM 3.1.
        """
        checkpoint.require_model_type(backend.model_types)
        match backend:
            case ObjectTrackerBackend.SAM2:
                return (
                    checkpoint.load_model(Sam2VideoModel),
                    checkpoint.load_processor(Sam2VideoProcessor),
                )
            case ObjectTrackerBackend.SAM3:
                # The package of SAM 3 imports this one.
                from ..models.sam3.multiplex_checkpoint import MultiplexCheckpoint

                MultiplexCheckpoint.refuse(checkpoint, "exporting its tracker, which runs with PyTorch only")
                return (
                    checkpoint.load_model(Sam3TrackerVideoModel),
                    checkpoint.load_processor(Sam3TrackerVideoProcessor),
                )
            case ObjectTrackerBackend.EDGETAM:
                return (
                    checkpoint.load_model(EdgeTamVideoModel),
                    checkpoint.load_processor(Sam2VideoProcessor),
                )

    def _apply(self, parameters: ObjectTrackingParameters) -> None:
        config: PreTrainedConfig = self.model.config
        if parameters.is_multimask_enabled is not None:
            config.multimask_output_in_sam = parameters.is_multimask_enabled
        if parameters.is_multimask_used_on_tracking is not None:
            config.multimask_output_for_tracking = parameters.is_multimask_used_on_tracking
        if parameters.multimask_minimum_point_count is not None:
            config.multimask_min_pt_num = parameters.multimask_minimum_point_count
        if parameters.multimask_maximum_point_count is not None:
            config.multimask_max_pt_num = parameters.multimask_maximum_point_count
        if parameters.attended_conditioning_frame_count is not None:
            config.max_cond_frame_num = parameters.attended_conditioning_frame_count or self.ALL_CONDITIONING_FRAMES
        minimum_point_count: int = int(config.multimask_min_pt_num)
        maximum_point_count: int = int(config.multimask_max_pt_num)
        if minimum_point_count > maximum_point_count:
            raise ValueError(
                f"the multimask point count range [{minimum_point_count}, {maximum_point_count}] is empty; override "
                + "multimask_minimum_point_count and multimask_maximum_point_count together."
            )

    def _start_offline(self, frames: Sequence[Image.Image]) -> ObjectTrackingSession:
        frame_device: torch.device = self._device_of(self.settings.is_frame_storage_on_device)
        inference_session: MemoryInferenceSession = self.processor.init_video_session(
            video=VideoFrameConverter.to_channels_first(frames),
            inference_device=self.device_placement.device,
            inference_state_device=self._device_of(self.settings.is_tracking_state_on_device),
            processing_device=frame_device,
            video_storage_device=frame_device,
            dtype=self.device_placement.dtype,
        )
        return MemoryTrackingSession(
            model=self.model,
            processor=self.processor,
            inference_session=inference_session,
            device_placement=self.device_placement,
            image_size=ImageSize.from_image(frames[0]),
            frame_count=len(frames),
            conditioning_frame_limit=self.settings.stream_conditioning_frame_limit,
        )

    def _start_streaming(self) -> ObjectTrackingSession:
        inference_session: MemoryInferenceSession = self.processor.init_video_session(
            inference_device=self.device_placement.device, dtype=self.device_placement.dtype
        )
        return MemoryTrackingSession(
            model=self.model,
            processor=self.processor,
            inference_session=inference_session,
            device_placement=self.device_placement,
            image_size=None,
            frame_count=0,
            conditioning_frame_limit=self.settings.stream_conditioning_frame_limit,
        )

    def _device_of(self, is_on_device: bool) -> torch.device:
        return self.device_placement.device if is_on_device else torch.device(Device.CPU)
