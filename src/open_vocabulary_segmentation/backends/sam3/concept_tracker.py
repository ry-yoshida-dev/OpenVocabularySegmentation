from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import torch
from image_size import ImageSize
from inference_engine import Device, RuntimeKind, TorchRuntime
from model_loader.transformers import TransformersLoader
from open_vocabulary_detector import Prompt, PromptKind
from PIL import Image
from transformers import Sam3VideoConfig, Sam3VideoModel, Sam3VideoProcessor
from transformers.models.sam3_video.modeling_sam3_video import Sam3VideoInferenceSession

from ...video.concept_tracking import (
    ConceptTracker,
    ConceptTrackerSettings,
    ConceptTrackingParameters,
    ConceptTrackingSession,
)
from ..checkpoint_config import CheckpointConfig
from ..exported_model_weights import ExportedModelWeights
from .concept_tracking_session import Sam3ConceptTrackingSession
from .graphs import Sam3VideoModules, Sam3VideoTowers
from .prompt_encoder import PromptEncoder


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

    The vision encoder (with the tracker neck), the detector and the heavy modules of the tracker run as graphs
    (``Sam3VideoTowers``); the video model keeps the session and the fusion logic. With ``ONNX`` and ``TRITON``, the
    model is rebuilt from the configuration and the remaining weights an export saved (``save_exported``), without
    the weights of the exported modules.
    """

    MODEL_TYPES: ClassVar[frozenset[str]] = frozenset({"sam3_video"})
    TRACKER_NECK_NAME: ClassVar[str] = "tracker_neck"

    def __init__(self, settings: ConceptTrackerSettings, towers: Sam3VideoTowers | None = None) -> None:
        """
        Check the checkpoint, then load the processor and model, make the model run its graphs and apply the
        parameter overrides.

        Parameters
        ----------
        settings : ConceptTrackerSettings
            Checkpoint, thresholds, device and precision.
        towers : Sam3VideoTowers | None, optional
            Graphs to run in place of the heavy modules of the model; by default its own modules with PyTorch. Required
            with ``ONNX`` and ``TRITON``, whose graphs ``ConceptTrackerSettings.build`` opens.

        Raises
        ------
        ValueError
            If the checkpoint is not a ``sam3_video`` checkpoint, or exported graphs are not given with ``ONNX`` or
            ``TRITON``.
        TypeError
            If the checkpoint does not hold a SAM 3 detector.
        """
        super().__init__(settings)
        self._runtime: TorchRuntime = TorchRuntime(settings.execution.device, settings.execution.precision)
        self._model: Sam3VideoModel
        self._processor: Sam3VideoProcessor
        if settings.execution.runtime is RuntimeKind.PYTORCH:
            self._model, self._processor = self.load_model(settings)
            self._runtime.prepare_model(self._model)
            if towers is None:
                towers = Sam3VideoModules.of(self._model).to_towers(self._runtime)
            towers.install(self._model)
        else:
            if towers is None:
                raise ValueError(
                    f"runtime {settings.execution.runtime} runs exported graphs; open them with settings.build()."
                )
            self._model, self._processor = self._load_exported(settings, towers)
            self._runtime.prepare_model(self._model)
        self._prompt_encoder: PromptEncoder = PromptEncoder(towers.concept, self._processor)
        self.apply_parameters(self._model, settings.parameters)

    @classmethod
    def load_model(
        cls, settings: ConceptTrackerSettings, attention_implementation: str | None = None
    ) -> tuple[Sam3VideoModel, Sam3VideoProcessor]:
        """
        Check the checkpoint and load the ``transformers`` video model and its processor, in float32 on the CPU.

        Parameters
        ----------
        settings : ConceptTrackerSettings
            Checkpoint.
        attention_implementation : str | None, optional
            Attention implementation of the model, e.g. ``"eager"`` to export it; None lets ``transformers`` choose.

        Returns
        -------
        tuple[Sam3VideoModel, Sam3VideoProcessor]
            Video model with its own modules, and its processor.

        Raises
        ------
        ValueError
            If the checkpoint is not a ``sam3_video`` checkpoint.
        """
        loader: TransformersLoader = settings.checkpoint_loader()
        CheckpointConfig.require_model_type(loader, cls.MODEL_TYPES)
        return (
            loader.load_model(Sam3VideoModel, attn_implementation=attention_implementation),
            Sam3VideoProcessor.from_pretrained(**loader.keywords),
        )

    @classmethod
    def save_exported(cls, model: Sam3VideoModel, directory: Path) -> None:
        """
        Save the configuration of a video model running its graphs and the weights it keeps, which an export
        directory needs besides the graphs.

        Parameters
        ----------
        model : Sam3VideoModel
            Video model after ``Sam3VideoTowers.install``, in float32 on the CPU; its tracker neck, which the vision
            graph runs, is left out.
        directory : Path
            Existing export directory.
        """
        ExportedModelWeights.save(model, directory, (cls.TRACKER_NECK_NAME,))

    @classmethod
    def _load_exported(
        cls, settings: ConceptTrackerSettings, towers: Sam3VideoTowers
    ) -> tuple[Sam3VideoModel, Sam3VideoProcessor]:
        loader: TransformersLoader = settings.checkpoint_loader()
        CheckpointConfig.require_model_type(loader, cls.MODEL_TYPES)
        directory: Path = Path(settings.weights_path)
        config: Sam3VideoConfig = Sam3VideoConfig.from_pretrained(**loader.keywords)
        # The model is built without memory on the meta device; the weights it keeps are assigned below and the
        # modules the graphs replace are never materialized.
        with torch.device("meta"):
            model: Sam3VideoModel = Sam3VideoModel(config)
        processor: Sam3VideoProcessor = Sam3VideoProcessor.from_pretrained(**loader.keywords)
        towers.install(model)
        ExportedModelWeights.load(model, directory, (cls.TRACKER_NECK_NAME,))
        return model, processor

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
        inference_session: Sam3VideoInferenceSession = self._processor.init_video_session(
            video=list(frames),
            inference_device=self._runtime.device,
            inference_state_device=self._device_of(self.settings.is_tracking_state_on_device),
            processing_device=frame_device,
            video_storage_device=frame_device,
            dtype=self._runtime.dtype,
        )
        return self._session_of(inference_session, prompt, ImageSize.from_image(frames[0]), len(frames))

    def _start_streaming(self, prompt: Prompt) -> ConceptTrackingSession:
        inference_session: Sam3VideoInferenceSession = self._processor.init_video_session(
            inference_device=self._runtime.device, dtype=self._runtime.dtype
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
            model=self._model,
            processor=self._processor,
            inference_session=inference_session,
            runtime=self._runtime,
            prompt_encoding=self._prompt_encoder.encode(prompt),
            settings=self.settings,
            image_size=image_size,
            frame_count=frame_count,
        )

    def _device_of(self, is_on_device: bool) -> torch.device:
        return self._runtime.device if is_on_device else torch.device(Device.CPU)
