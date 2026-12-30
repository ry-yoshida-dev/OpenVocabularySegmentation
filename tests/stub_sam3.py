from collections.abc import Sequence
from typing import ClassVar

import torch
from inference_engine import Device, ModelRuntime, Precision, TorchDevicePlacement, TorchModelRuntime
from PIL import Image

from open_vocabulary_segmentation.backends.sam.models.sam3.parts import (
    Sam3ConceptParts,
    Sam3DetectorModule,
    Sam3GeometryModule,
    Sam3TextModule,
    Sam3VisionModule,
)


class StubVision(torch.nn.Module):
    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        features: torch.Tensor = torch.zeros(len(pixel_values), 1, 2, 2)
        cls_token: torch.Tensor = torch.zeros(len(pixel_values), 1, StubSam3.HIDDEN_SIZE)
        return features, features, features, features, cls_token


class StubText(torch.nn.Module):
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return input_ids.unsqueeze(-1).expand(-1, -1, StubSam3.HIDDEN_SIZE).float()


class StubGeometry(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.call_count: int = 0

    def forward(
        self,
        boxes: torch.Tensor,
        box_labels: torch.Tensor,
        backbone_features_2: torch.Tensor,
        position_encoding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.call_count += 1
        token_count: int = int(boxes.shape[1]) + 1
        features: torch.Tensor = torch.full((1, token_count, StubSam3.HIDDEN_SIZE), float(-self.call_count))
        return features, torch.ones(1, token_count, dtype=torch.long)


class StubDetector(torch.nn.Module):
    def forward(self, prompt_features: torch.Tensor, prompt_mask: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(torch.zeros(len(prompt_features)) for _ in Sam3DetectorModule.OUTPUT_NAMES)


class StubSam3:
    """
    SAM 3 parts and processor in one: text features encode the token ids, geometry features the box count.

    Every text reads ``TEXT_TOKEN_COUNT`` valid tokens whose ids are the index of the text; a geometry encoding has one
    token per box plus the CLS token, filled with minus the number of the call so that cached geometry is recognized.
    """

    HIDDEN_SIZE: ClassVar[int] = 4
    TEXT_TOKEN_COUNT: ClassVar[int] = 3

    def __init__(self) -> None:
        self.tokenizer: StubSam3 = self
        self.image_processor: StubSam3 = self
        self._geometry: StubGeometry = StubGeometry()
        device_placement: TorchDevicePlacement = TorchDevicePlacement(Device.CPU, Precision.FLOAT32)
        self.parts: Sam3ConceptParts[ModelRuntime] = Sam3ConceptParts(
            vision=TorchModelRuntime(StubVision(), device_placement, ("pixel_values",), Sam3VisionModule.OUTPUT_NAMES),
            text=TorchModelRuntime(
                StubText(), device_placement, Sam3TextModule.INPUT_NAMES, Sam3TextModule.OUTPUT_NAMES
            ),
            geometry=TorchModelRuntime(
                self._geometry,
                device_placement,
                (*Sam3GeometryModule.BOX_INPUT_NAMES, *Sam3GeometryModule.FEATURE_NAMES),
                Sam3GeometryModule.OUTPUT_NAMES,
            ),
            detector=TorchModelRuntime(
                StubDetector(), device_placement, Sam3DetectorModule.PROMPT_INPUT_NAMES, Sam3DetectorModule.OUTPUT_NAMES
            ),
        )

    @property
    def geometry_call_count(self) -> int:
        return self._geometry.call_count

    def __call__(
        self,
        texts: Sequence[str] | None = None,
        images: Sequence[Image.Image] | None = None,
        return_tensors: str = "pt",
        padding: str = "max_length",
        max_length: int = 32,
    ) -> dict[str, torch.Tensor]:
        if images is not None:
            return {"pixel_values": torch.zeros(len(images), 3, 8, 8)}
        if texts is None:
            raise ValueError("texts or images are needed.")
        attention_mask: torch.Tensor = torch.zeros(len(texts), max_length, dtype=torch.long)
        attention_mask[:, : self.TEXT_TOKEN_COUNT] = 1
        input_ids: torch.Tensor = torch.arange(len(texts)).unsqueeze(1).expand(-1, max_length)
        return {"input_ids": input_ids, "attention_mask": attention_mask}
