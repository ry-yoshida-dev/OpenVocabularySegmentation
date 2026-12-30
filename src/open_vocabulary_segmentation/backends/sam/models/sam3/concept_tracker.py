from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Self

import torch
from image_tools import ImageSize
from inference_engine import Device, ModelRuntime, TorchDevicePlacement
from open_vocabulary_detector import Prompt, PromptKind
from PIL import Image
from transformers import Sam3VideoModel, Sam3VideoProcessor
from transformers.models.sam3_video.modeling_sam3_video import Sam3VideoInferenceSession

from .....loading.checkpoint import Checkpoint
from .....preprocessing import VideoFrameConverter
from .....video.concept_tracking import (
    ConceptTracker,
    ConceptTrackerSettings,
    ConceptTrackingParameters,
    ConceptTrackingSession,
)
from .concept_tracking_session import Sam3ConceptTrackingSession
from .multiplex_checkpoint import MultiplexCheckpoint
from .parts import Sam3VideoParts
from .prompt_encoder import PromptEncoder


@dataclass(eq=False)
class Sam3ConceptTracker(ConceptTracker):
    """
    SAM 3 video concept tracker backed by ``transformers.Sam3VideoModel``.

    SAM 3 video runs the SAM 3 detector on every frame and the SAM 3 tracker on every track, matches detections with
    tracks, starts tracks for new instances and removes duplicate and spurious tracks during a hot start. Text and
    visual queries are encoded by ``PromptEncoder`` for the detector, so reference images define concepts as on
    still images.
    ``ConceptTrackingParameters`` override the thresholds of this fusion on the loaded model; a hot start shorter
    than its frame counts is rejected, since it would silently disable the removal. Mask post-processing
    (hole filling, speck removal, NMS) needs the optional ``kernels`` package; without it, ``transformers`` skips it.

    The vision encoder (with the tracker neck), the detector and the heavy modules of the tracker run as parts
    (``Sam3VideoParts``); the video model keeps the session and the fusion logic.

    Attributes
    ----------
    settings : ConceptTrackerSettings
        Thresholds, session options and parameter overrides, which are applied to ``model``.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    model : Sam3VideoModel
        Video model prepared by ``device_placement``, with its parts installed.
    processor : Sam3VideoProcessor
        Processor of the checkpoint of the model.
    device_placement : TorchDevicePlacement
        Device and dtype the model runs with outside its parts.
    prompt_encoder : PromptEncoder
        Encoder of the prompts on the concept parts of the model.

    Raises
    ------
    ValueError
        If the overrides leave the hot start shorter than its frame counts.
    """

    MODEL_TYPES: ClassVar[frozenset[str]] = frozenset({"sam3_video"})

    model: Sam3VideoModel
    processor: Sam3VideoProcessor
    device_placement: TorchDevicePlacement
    prompt_encoder: PromptEncoder

    def __post_init__(self) -> None:
        self.apply_parameters(self.model, self.settings.parameters)

    @classmethod
    def from_checkpoint(cls, settings: ConceptTrackerSettings, checkpoint: Checkpoint) -> Self:
        """
        Load the model of a checkpoint and run its own modules as parts with PyTorch.

        Parameters
        ----------
        settings : ConceptTrackerSettings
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
        model, processor = cls.load_model(checkpoint)
        device_placement.prepare_model(model)
        parts: Sam3VideoParts[ModelRuntime] = Sam3VideoParts.modules_of(model).to_runtime(device_placement)
        parts.install(model)
        return cls(
            settings=settings,
            license=checkpoint.license,
            model=model,
            processor=processor,
            device_placement=device_placement,
            prompt_encoder=PromptEncoder(parts.concept, processor),
        )

    @classmethod
    def load_model(
        cls, checkpoint: Checkpoint, attention_implementation: str | None = None
    ) -> tuple[Sam3VideoModel, Sam3VideoProcessor]:
        """
        Check the checkpoint and load the ``transformers`` video model and its processor, in float32 on the CPU.

        Parameters
        ----------
        checkpoint : Checkpoint
            Checkpoint to load.
        attention_implementation : str | None, optional
            Attention implementation of the model, e.g. ``"eager"`` to export it; None lets ``transformers`` choose.

        Returns
        -------
        tuple[Sam3VideoModel, Sam3VideoProcessor]
            Video model with its own modules, and its processor.

        Raises
        ------
        ValueError
            If the checkpoint is not a ``sam3_video`` checkpoint, or one of SAM 3.1.
        """
        checkpoint.require_model_type(cls.MODEL_TYPES)
        MultiplexCheckpoint.refuse(checkpoint, "concept tracking, only for object tracking")
        return (
            checkpoint.load_model(Sam3VideoModel, attn_implementation=attention_implementation),
            checkpoint.load_processor(Sam3VideoProcessor),
        )

    @property
    def supported_prompt_kinds(self) -> frozenset[PromptKind]:
        """
        Query kinds the tracker accepts.

        Returns
        -------
        frozenset[PromptKind]
            ``TEXT`` and ``VISUAL``.
        """
        return frozenset({PromptKind.TEXT, PromptKind.VISUAL})

    @staticmethod
    def apply_parameters(model: Sam3VideoModel, parameters: ConceptTrackingParameters) -> None:
        """
        Override the fusion thresholds of a video model, which it reads on every frame.

        Parameters
        ----------
        model : Sam3VideoModel
            Loaded SAM 3 video model.
        parameters : ConceptTrackingParameters
            Overrides; ``None`` keeps the value of the model.

        Raises
        ------
        ValueError
            If the hot start is shorter than its frame counts, so no track would ever be removed.
        """
        if parameters.detection_threshold is not None:
            model.score_threshold_detection = parameters.detection_threshold
        if parameters.new_track_threshold is not None:
            model.new_det_thresh = parameters.new_track_threshold
        if parameters.detection_nms_iou_threshold is not None:
            model.det_nms_thresh = parameters.detection_nms_iou_threshold
        if parameters.association_iou_threshold is not None:
            model.assoc_iou_thresh = parameters.association_iou_threshold
        if parameters.track_association_iou_threshold is not None:
            model.trk_assoc_iou_thresh = parameters.track_association_iou_threshold
        if parameters.hotstart_delay is not None:
            model.hotstart_delay = parameters.hotstart_delay
        if parameters.hotstart_unmatched_frame_count is not None:
            model.hotstart_unmatch_thresh = parameters.hotstart_unmatched_frame_count
        if parameters.hotstart_duplicate_frame_count is not None:
            model.hotstart_dup_thresh = parameters.hotstart_duplicate_frame_count
        if parameters.recondition_interval is not None:
            model.recondition_every_nth_frame = parameters.recondition_interval
        if parameters.recondition_confidence_threshold is not None:
            model.high_conf_thresh = parameters.recondition_confidence_threshold
        if parameters.recondition_iou_threshold is not None:
            model.high_iou_thresh = parameters.recondition_iou_threshold
        if parameters.occlusion_suppression_iou_threshold is not None:
            model.suppress_overlapping_based_on_recent_occlusion_threshold = (
                parameters.occlusion_suppression_iou_threshold
            )
        if parameters.max_object_count is not None:
            model.max_num_objects = parameters.max_object_count
        if parameters.fill_hole_area is not None:
            model.fill_hole_area = parameters.fill_hole_area
        hotstart_delay: int = int(model.hotstart_delay)
        hotstart_frame_count: int = max(int(model.hotstart_unmatch_thresh), int(model.hotstart_dup_thresh))
        if hotstart_delay > 0 and hotstart_frame_count > hotstart_delay:
            raise ValueError(
                f"hotstart_delay ({hotstart_delay}) is shorter than the hot start frame counts "
                + f"({hotstart_frame_count}), so no track would ever be removed; lower "
                + "hotstart_unmatched_frame_count and hotstart_duplicate_frame_count too."
            )

    def _start_offline(self, frames: Sequence[Image.Image], prompt: Prompt) -> ConceptTrackingSession:
        frame_device: torch.device = self._device_of(self.settings.is_frame_storage_on_device)
        inference_session: Sam3VideoInferenceSession = self.processor.init_video_session(
            video=VideoFrameConverter.to_channels_first(frames),
            inference_device=self.device_placement.device,
            inference_state_device=self._device_of(self.settings.is_tracking_state_on_device),
            processing_device=frame_device,
            video_storage_device=frame_device,
            dtype=self.device_placement.dtype,
        )
        return self._session_of(inference_session, prompt, ImageSize.from_image(frames[0]), len(frames))

    def _start_streaming(self, prompt: Prompt) -> ConceptTrackingSession:
        inference_session: Sam3VideoInferenceSession = self.processor.init_video_session(
            inference_device=self.device_placement.device, dtype=self.device_placement.dtype
        )
        return self._session_of(inference_session, prompt, None, 0)

    def _session_of(
        self,
        inference_session: Sam3VideoInferenceSession,
        prompt: Prompt,
        image_size: ImageSize | None,
        frame_count: int,
    ) -> ConceptTrackingSession:
        return Sam3ConceptTrackingSession(
            model=self.model,
            processor=self.processor,
            inference_session=inference_session,
            device_placement=self.device_placement,
            prompt_encoding=self.prompt_encoder.encode(prompt),
            settings=self.settings,
            image_size=image_size,
            frame_count=frame_count,
        )

    def _device_of(self, is_on_device: bool) -> torch.device:
        return self.device_placement.device if is_on_device else torch.device(Device.CPU)
