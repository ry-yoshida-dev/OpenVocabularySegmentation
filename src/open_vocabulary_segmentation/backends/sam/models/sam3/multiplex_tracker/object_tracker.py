from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Self

import torch
from inference_engine import Device, TorchDevicePlacement
from PIL import Image
from sam31_tracker import BucketPool, MemoryLimits, MultiplexTrackerModel
from transformers import Sam3TrackerVideoConfig, Sam3TrackerVideoProcessor

from ......loading.checkpoint import Checkpoint
from ......video.object_tracking import (
    ObjectTracker,
    ObjectTrackerSettings,
    ObjectTrackingParameters,
    ObjectTrackingSession,
)
from ..multiplex_checkpoint import MultiplexCheckpoint
from .tracking_session import MultiplexTrackingSession


@dataclass(eq=False)
class MultiplexObjectTracker(ObjectTracker):
    """
    Video object tracker of SAM 3.1, which follows up to 16 objects in one pass.

    Attributes
    ----------
    settings : ObjectTrackerSettings
        Session options and parameter overrides.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    model : MultiplexTrackerModel
        Model prepared by ``device_placement``.
    processor : Sam3TrackerVideoProcessor
        Processor of the checkpoint of the model.
    device_placement : TorchDevicePlacement
        Device and dtype the model runs with.
    limits : MemoryLimits
        How much of the past a frame attends to.

    Raises
    ------
    ValueError
        If the overrides ask for a single mask on tracked frames, which SAM 3.1 has no head for.
    """

    MULTIMASK_MAXIMUM_POINT_COUNT: ClassVar[int] = 1
    ATTENDED_PROMPTED_FRAME_COUNT: ClassVar[int] = 4

    model: MultiplexTrackerModel
    processor: Sam3TrackerVideoProcessor
    device_placement: TorchDevicePlacement
    limits: MemoryLimits

    def __post_init__(self) -> None:
        parameters: ObjectTrackingParameters = self.settings.parameters
        if (
            parameters.is_multimask_enabled is False
            or parameters.is_multimask_used_on_tracking is False
            or parameters.multimask_minimum_point_count
        ):
            raise ValueError(
                "SAM 3.1 tracks with three candidate masks only: is_multimask_enabled and "
                + "is_multimask_used_on_tracking cannot be false, nor multimask_minimum_point_count above 0."
            )

    @classmethod
    def from_checkpoint(cls, settings: ObjectTrackerSettings, checkpoint: Checkpoint) -> Self:
        """
        Load the model of a checkpoint.

        Parameters
        ----------
        settings : ObjectTrackerSettings
            Device, precision and parameter overrides.
        checkpoint : Checkpoint
            SAM 3.1 checkpoint.

        Returns
        -------
        Self
            Loaded tracker.

        Raises
        ------
        FileNotFoundError
            If the checkpoint has no weights of SAM 3.1.
        ValueError
            If the tensors are not those of SAM 3.1, or an override does not fit it.
        """
        multiplex_checkpoint: MultiplexCheckpoint = MultiplexCheckpoint(checkpoint)
        config: Sam3TrackerVideoConfig = multiplex_checkpoint.load_tracker_configuration()
        attended_count: int | None = settings.parameters.attended_conditioning_frame_count
        model: MultiplexTrackerModel = MultiplexTrackerModel.from_checkpoint_tensors(
            config, multiplex_checkpoint.load_promptable_model(), multiplex_checkpoint.load_tracker_tensors()
        )
        device_placement: TorchDevicePlacement = TorchDevicePlacement(
            settings.execution.device, settings.execution.precision
        )
        device_placement.prepare_model(model)
        return cls(
            settings=settings,
            license=checkpoint.license,
            model=model,
            processor=checkpoint.load_processor(Sam3TrackerVideoProcessor),
            device_placement=device_placement,
            limits=MemoryLimits(
                mask_memory_count=config.num_maskmem,
                pointer_frame_count=config.max_object_pointers_in_encoder,
                attended_prompted_frame_count=(
                    cls.ATTENDED_PROMPTED_FRAME_COUNT if attended_count is None else attended_count
                ),
            ),
        )

    def _start_offline(self, frames: Sequence[Image.Image]) -> ObjectTrackingSession:
        return self._start(frames)

    def _start_streaming(self) -> ObjectTrackingSession:
        return self._start(None)

    def _start(self, frames: Sequence[Image.Image] | None) -> MultiplexTrackingSession:
        # The memory of a stream is bounded, so it stays on the device.
        is_on_device: bool = frames is None or self.settings.is_tracking_state_on_device
        storage_device: torch.device = self.device_placement.device if is_on_device else torch.device(Device.CPU)
        maximum_count: int | None = self.settings.parameters.multimask_maximum_point_count
        return MultiplexTrackingSession(
            model=self.model,
            processor=self.processor,
            device_placement=self.device_placement,
            pool=BucketPool(
                self.model,
                self.limits,
                self.MULTIMASK_MAXIMUM_POINT_COUNT if maximum_count is None else maximum_count,
                storage_device,
            ),
            storage_device=storage_device,
            frames=frames,
            is_frame_storage_on_device=self.settings.is_frame_storage_on_device,
            prompted_frame_limit=self.settings.stream_conditioning_frame_limit,
        )
