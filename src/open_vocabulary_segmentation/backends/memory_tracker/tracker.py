from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import Device, RuntimeKind, TorchRuntime
from open_vocabulary_detector import ImageSize
from PIL import Image
from transformers import (
    EdgeTamVideoConfig,
    EdgeTamVideoModel,
    PreTrainedConfig,
    Sam2VideoConfig,
    Sam2VideoModel,
    Sam2VideoProcessor,
    Sam3TrackerVideoConfig,
    Sam3TrackerVideoModel,
    Sam3TrackerVideoProcessor,
)

from ...options import TrackerBackend
from ...video.object_tracking import ObjectTracker, ObjectTrackerSettings, ObjectTrackingParameters, TrackingSession
from ..checkpoint_config import CheckpointConfig
from .graphs import MemoryTrackerModules, MemoryTrackerTowers
from .model_types import MemoryInferenceSession, MemoryTrackerModel, MemoryTrackerProcessor
from .session import MemoryTrackingSession


class MemoryObjectTracker(ObjectTracker):
    """
    Video object tracker with a memory of past frames: SAM 2 / SAM 2.1 (``Sam2VideoModel``), the SAM 3 tracker
    (``Sam3TrackerVideoModel``) and EdgeTAM (``EdgeTamVideoModel``).

    The SAM 2 and EdgeTAM checkpoints are video checkpoints driven by the SAM 2 video processor; the SAM 3 tracker
    loads from the SAM 3 checkpoint (``sam3_video``), whose detector weights it ignores. ``ObjectTrackingParameters``
    override the mask head and memory selection in the configuration of the loaded model, which the model reads on
    every frame; a point count range left empty by mixing an override with the checkpoint value is rejected.

    The image encoder, mask decoder, memory attention and memory encoder of the model run as graphs
    (``MemoryTrackerTowers``); the model keeps the session and the tracking logic. With ``ONNX`` and ``TRITON``,
    the model is rebuilt from the configuration and the remaining weights an export saved (``save_exported``),
    without the weights of the exported modules.
    """

    ALL_CONDITIONING_FRAMES: ClassVar[int] = -1
    EXPORTED_WEIGHTS_FILE: ClassVar[str] = "tracker_weights.pt"
    VISION_ENCODER_NAME: ClassVar[str] = "vision_encoder"

    BACKENDS: ClassVar[frozenset[TrackerBackend]] = frozenset(TrackerBackend)

    def __init__(self, settings: ObjectTrackerSettings, towers: MemoryTrackerTowers | None = None) -> None:
        """
        Check the checkpoint, then load the processor and model, make the model run its graphs and apply the
        parameter overrides.

        Parameters
        ----------
        settings : ObjectTrackerSettings
            Backend, checkpoint, device, precision and parameter overrides.
        towers : MemoryTrackerTowers | None, optional
            Graphs to run in place of the heavy modules of the model; by default its own modules with PyTorch. Required
            with ``ONNX`` and ``TRITON``, whose graphs ``ObjectTrackerSettings.build`` opens.

        Raises
        ------
        ValueError
            If the checkpoint is not one of the backend's model types, exported graphs are not given with ``ONNX`` or
            ``TRITON``, or the multimask point count range of the overrides and the checkpoint is empty.
        """
        super().__init__(settings)
        self._runtime: TorchRuntime = TorchRuntime(settings.device, settings.precision)
        self._model: MemoryTrackerModel
        self._processor: MemoryTrackerProcessor
        if settings.runtime is RuntimeKind.PYTORCH:
            self._model, self._processor = self.load_model(settings)
            self._runtime.prepare_model(self._model)
            if towers is None:
                towers = MemoryTrackerModules.of(self._model).to_towers(self._runtime)
            towers.install(self._model)
        else:
            if towers is None:
                raise ValueError(f"runtime {settings.runtime} runs exported graphs; open them with settings.build().")
            self._model, self._processor = self._load_exported(settings, towers)
            self._runtime.prepare_model(self._model)
        self._apply(settings.parameters)

    @staticmethod
    def load_model(settings: ObjectTrackerSettings) -> tuple[MemoryTrackerModel, MemoryTrackerProcessor]:
        """
        Check the checkpoint and load the ``transformers`` video model and its processor, in float32 on the CPU.

        Parameters
        ----------
        settings : ObjectTrackerSettings
            Backend and checkpoint.

        Returns
        -------
        tuple[MemoryTrackerModel, MemoryTrackerProcessor]
            Video model with its own modules, and its processor.

        Raises
        ------
        ValueError
            If the checkpoint is not one of the backend's model types.
        """
        CheckpointConfig.require_model_type(settings.weights_path, settings.backend.model_types)
        match settings.backend:
            case TrackerBackend.SAM2:
                return (
                    Sam2VideoModel.from_pretrained(settings.weights_path),
                    Sam2VideoProcessor.from_pretrained(settings.weights_path),
                )
            case TrackerBackend.SAM3:
                return (
                    Sam3TrackerVideoModel.from_pretrained(settings.weights_path),
                    Sam3TrackerVideoProcessor.from_pretrained(settings.weights_path),
                )
            case TrackerBackend.EDGETAM:
                return (
                    EdgeTamVideoModel.from_pretrained(settings.weights_path),
                    Sam2VideoProcessor.from_pretrained(settings.weights_path),
                )

    @classmethod
    def save_exported(cls, model: MemoryTrackerModel, directory: Path) -> None:
        """
        Save the configuration of a video model running its graphs and the weights it keeps, which an export
        directory needs besides the graphs.

        Parameters
        ----------
        model : MemoryTrackerModel
            Video model after ``MemoryTrackerTowers.install``, in float32 on the CPU; its image encoder, which the
            graphs replace, is left out.
        directory : Path
            Existing export directory.
        """
        model.config.save_pretrained(str(directory))
        prefix: str = f"{cls.VISION_ENCODER_NAME}."
        weights: dict[str, torch.Tensor] = {
            name: tensor.detach().clone() for name, tensor in model.state_dict().items() if not name.startswith(prefix)
        }
        torch.save(weights, directory / cls.EXPORTED_WEIGHTS_FILE)

    @classmethod
    def _load_exported(
        cls, settings: ObjectTrackerSettings, towers: MemoryTrackerTowers
    ) -> tuple[MemoryTrackerModel, MemoryTrackerProcessor]:
        CheckpointConfig.require_model_type(settings.weights_path, settings.backend.model_types)
        directory: Path = Path(settings.weights_path)
        model: MemoryTrackerModel
        processor: MemoryTrackerProcessor
        # The model is built without memory on the meta device; the weights it keeps are assigned below and the
        # modules the graphs replace are never materialized.
        match settings.backend:
            case TrackerBackend.SAM2:
                sam2_config: Sam2VideoConfig = Sam2VideoConfig.from_pretrained(directory)
                with torch.device("meta"):
                    model = Sam2VideoModel(sam2_config)
                processor = Sam2VideoProcessor.from_pretrained(directory)
            case TrackerBackend.SAM3:
                sam3_config: Sam3TrackerVideoConfig = Sam3TrackerVideoConfig.from_pretrained(directory)
                with torch.device("meta"):
                    model = Sam3TrackerVideoModel(sam3_config)
                processor = Sam3TrackerVideoProcessor.from_pretrained(directory)
            case TrackerBackend.EDGETAM:
                edgetam_config: EdgeTamVideoConfig = EdgeTamVideoConfig.from_pretrained(directory)
                with torch.device("meta"):
                    model = EdgeTamVideoModel(edgetam_config)
                processor = Sam2VideoProcessor.from_pretrained(directory)
        towers.install(model)
        setattr(model, cls.VISION_ENCODER_NAME, None)
        weights: dict[str, torch.Tensor] = torch.load(
            directory / cls.EXPORTED_WEIGHTS_FILE, map_location="cpu", weights_only=True
        )
        model.load_state_dict(weights, strict=True, assign=True)
        return model, processor

    def _apply(self, parameters: ObjectTrackingParameters) -> None:
        config: PreTrainedConfig = self._model.config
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

    def _start_offline(self, frames: Sequence[Image.Image]) -> TrackingSession:
        frame_device: torch.device = self._device_of(self.settings.is_frame_storage_on_device)
        inference_session: MemoryInferenceSession = self._processor.init_video_session(
            video=list(frames),
            inference_device=self._runtime.device,
            inference_state_device=self._device_of(self.settings.is_tracking_state_on_device),
            processing_device=frame_device,
            video_storage_device=frame_device,
            dtype=self._runtime.dtype,
        )
        return MemoryTrackingSession(
            model=self._model,
            processor=self._processor,
            inference_session=inference_session,
            runtime=self._runtime,
            image_size=ImageSize.from_image(frames[0]),
            frame_count=len(frames),
            conditioning_frame_limit=self.settings.stream_conditioning_frame_limit,
        )

    def _start_streaming(self) -> TrackingSession:
        inference_session: MemoryInferenceSession = self._processor.init_video_session(
            inference_device=self._runtime.device, dtype=self._runtime.dtype
        )
        return MemoryTrackingSession(
            model=self._model,
            processor=self._processor,
            inference_session=inference_session,
            runtime=self._runtime,
            image_size=None,
            frame_count=0,
            conditioning_frame_limit=self.settings.stream_conditioning_frame_limit,
        )

    def _device_of(self, is_on_device: bool) -> torch.device:
        return self._runtime.device if is_on_device else torch.device(Device.CPU)
