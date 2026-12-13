import string
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from geometry import Box2DFormat, Boxes2D
from PIL import Image
from transformers import (
    CLIPTextConfig,
    CLIPTokenizer,
    EdgeTamConfig,
    EdgeTamModel,
    Sam2Config,
    Sam2ImageProcessor,
    Sam2Model,
    Sam2Processor,
    Sam3Config,
    Sam3ImageProcessor,
    Sam3Model,
    Sam3Processor,
    Sam3TrackerConfig,
    Sam3TrackerModel,
    Sam3TrackerProcessor,
    SamConfig,
    SamImageProcessor,
    SamModel,
    SamProcessor,
)
from transformers.models.sam.configuration_sam import SamMaskDecoderConfig, SamPromptEncoderConfig, SamVisionConfig

from open_vocabulary_segmentation import Prompt, PromptableBackend, TextQuery, VisualQuery, VisualReference

RUN_SLOW_OPTION: str = "--run-slow"
SLOW_MARKER: str = "slow"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(RUN_SLOW_OPTION, action="store_true", default=False, help="run tests that load real models")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption(RUN_SLOW_OPTION):
        return
    skip_slow: pytest.MarkDecorator = pytest.mark.skip(reason=f"needs {RUN_SLOW_OPTION}")
    for item in items:
        if SLOW_MARKER in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture
def mixed_prompt() -> Prompt:
    reference: VisualReference = VisualReference(
        image=Image.new("RGB", (8, 8)),
        boxes=Boxes2D.register(value=np.array([[0.0, 0.0, 4.0, 4.0]]), box2d_format=Box2DFormat.XYXY),
    )
    return Prompt({"car": (TextQuery("car"), VisualQuery((reference,))), "dog": (TextQuery("dog"),)})


SAM_INPUT_SIZE: int = 64
SAM3_INPUT_SIZE: int = 56
DECODER_HIDDEN_SIZE: int = 32
PROMPT_ENCODER_CONFIG: dict[str, object] = {"hidden_size": DECODER_HIDDEN_SIZE, "mask_input_channels": 4}
MASK_DECODER_CONFIG: dict[str, object] = {
    "hidden_size": DECODER_HIDDEN_SIZE,
    "mlp_dim": 64,
    "num_attention_heads": 2,
    "iou_head_hidden_dim": DECODER_HIDDEN_SIZE,
}
# Three feature maps of 16, 8 and 4 cells per side for every SAM 2-family model.
SAM2_FEATURE_SIZES: list[list[int]] = [[16, 16], [8, 8], [4, 4]]
# Standard deviation of the random weights: the default initialization of tiny models gives logits near 1e-5, which
# no prompt visibly changes.
WEIGHT_SCALE: float = 0.3


def randomized[ModelT: torch.nn.Module](model: ModelT) -> ModelT:
    """Draw every weight of a tiny model from N(0, WEIGHT_SCALE), so its logits are large and follow the prompts."""
    generator: torch.Generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * WEIGHT_SCALE)
    return model


def save_sam(directory: Path) -> None:
    vision: SamVisionConfig = SamVisionConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=SAM_INPUT_SIZE,
        patch_size=8,
        output_channels=DECODER_HIDDEN_SIZE,
        mlp_dim=64,
        global_attn_indexes=[1],
        window_size=4,
        num_pos_feats=DECODER_HIDDEN_SIZE // 2,
    )
    config: SamConfig = SamConfig(
        vision_config=vision,
        prompt_encoder_config=SamPromptEncoderConfig(
            hidden_size=DECODER_HIDDEN_SIZE, mask_input_channels=4, image_size=SAM_INPUT_SIZE, patch_size=8
        ),
        mask_decoder_config=SamMaskDecoderConfig(
            hidden_size=DECODER_HIDDEN_SIZE, mlp_dim=64, num_attention_heads=2, iou_head_hidden_dim=DECODER_HIDDEN_SIZE
        ),
    )
    randomized(SamModel(config)).save_pretrained(directory)
    image_processor: SamImageProcessor = SamImageProcessor(
        size={"longest_edge": SAM_INPUT_SIZE},
        pad_size={"height": SAM_INPUT_SIZE, "width": SAM_INPUT_SIZE},
        mask_size={"longest_edge": 32},
        mask_pad_size={"height": 32, "width": 32},
    )
    SamProcessor(image_processor=image_processor).save_pretrained(directory)


def sam2_prompt_encoder_config(input_size: int, patch_size: int) -> dict[str, object]:
    return {**PROMPT_ENCODER_CONFIG, "image_size": input_size, "patch_size": patch_size}


def save_sam2(directory: Path) -> None:
    backbone: dict[str, object] = {
        "model_type": "sam2_hiera_det_model",
        "hidden_size": 8,
        "num_attention_heads": 1,
        "image_size": [SAM_INPUT_SIZE, SAM_INPUT_SIZE],
        "embed_dim_per_stage": [8, 16, 32, 64],
        "num_attention_heads_per_stage": [1, 1, 1, 1],
        "blocks_per_stage": [1, 1, 2, 1],
        "window_size_per_stage": [4, 4, 2, 2],
        "global_attention_blocks": [3],
        "window_positional_embedding_background_size": [2, 2],
    }
    vision: dict[str, object] = {
        "backbone_config": backbone,
        "backbone_channel_list": [64, 32, 16, 8],
        "backbone_feature_sizes": SAM2_FEATURE_SIZES,
        "fpn_hidden_size": DECODER_HIDDEN_SIZE,
    }
    randomized(
        Sam2Model(
            Sam2Config(
                vision_config=vision,
                prompt_encoder_config=sam2_prompt_encoder_config(SAM_INPUT_SIZE, 16),
                mask_decoder_config=MASK_DECODER_CONFIG,
            )
        )
    ).save_pretrained(directory)
    sam2_processor(SAM_INPUT_SIZE).save_pretrained(directory)


def save_edgetam(directory: Path) -> None:
    backbone: dict[str, object] = {
        "model_type": "timm_wrapper",
        "architecture": "repvit_m1",
        "model_args": {"in_chans": 3, "features_only": True, "out_indices": [0, 1, 2, 3]},
        "num_classes": 2,
    }
    vision: dict[str, object] = {
        "backbone_config": backbone,
        "backbone_channel_list": [384, 192, 96, 48],
        "backbone_feature_sizes": SAM2_FEATURE_SIZES,
        "fpn_hidden_size": DECODER_HIDDEN_SIZE,
    }
    randomized(
        EdgeTamModel(
            EdgeTamConfig(
                vision_config=vision,
                prompt_encoder_config=sam2_prompt_encoder_config(SAM_INPUT_SIZE, 16),
                mask_decoder_config=MASK_DECODER_CONFIG,
            )
        )
    ).save_pretrained(directory)
    sam2_processor(SAM_INPUT_SIZE).save_pretrained(directory)


def sam3_vision_config() -> dict[str, object]:
    backbone: dict[str, object] = {
        "model_type": "sam3_vit_model",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "image_size": SAM3_INPUT_SIZE,
        "patch_size": 14,
        "window_size": 2,
        "global_attn_indexes": [1],
        "pretrain_image_size": SAM3_INPUT_SIZE,
    }
    return {
        "backbone_config": backbone,
        "fpn_hidden_size": DECODER_HIDDEN_SIZE,
        "backbone_feature_sizes": SAM2_FEATURE_SIZES,
    }


def save_sam3_tracker(directory: Path) -> None:
    vision: dict[str, object] = sam3_vision_config()
    randomized(
        Sam3TrackerModel(
            Sam3TrackerConfig(
                vision_config=vision,
                prompt_encoder_config=sam2_prompt_encoder_config(SAM3_INPUT_SIZE, 14),
                mask_decoder_config=MASK_DECODER_CONFIG,
            )
        )
    ).save_pretrained(directory)
    image_processor: Sam2ImageProcessor = Sam2ImageProcessor(
        size={"height": SAM3_INPUT_SIZE, "width": SAM3_INPUT_SIZE}, mask_size={"height": 16, "width": 16}
    )
    Sam3TrackerProcessor(image_processor=image_processor).save_pretrained(directory)


def save_sam3_concept(directory: Path) -> None:
    """
    Save a tiny random SAM 3 detector, with a tokenizer of single lowercase letters and an image processor at
    ``SAM3_INPUT_SIZE``.
    """
    layers: dict[str, object] = {"hidden_size": DECODER_HIDDEN_SIZE, "num_attention_heads": 2, "intermediate_size": 64}
    vocabulary: dict[str, int] = {"<|startoftext|>": 0, "<|endoftext|>": 1}
    for letter in string.ascii_lowercase:
        vocabulary[letter] = len(vocabulary)
        vocabulary[f"{letter}</w>"] = len(vocabulary)
    text_config: CLIPTextConfig = CLIPTextConfig(
        vocab_size=len(vocabulary),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
        projection_dim=32,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=1,
    )
    randomized(
        Sam3Model(
            Sam3Config(
                vision_config=sam3_vision_config(),
                text_config=text_config.to_dict(),
                geometry_encoder_config={**layers, "num_layers": 1},
                detr_encoder_config={**layers, "num_layers": 1},
                detr_decoder_config={**layers, "num_layers": 2, "num_queries": 8},
                mask_decoder_config={"hidden_size": DECODER_HIDDEN_SIZE, "num_attention_heads": 2},
            )
        )
    ).save_pretrained(directory)
    image_processor: Sam3ImageProcessor = Sam3ImageProcessor(
        size={"height": SAM3_INPUT_SIZE, "width": SAM3_INPUT_SIZE}, mask_size={"height": 16, "width": 16}
    )
    Sam3Processor(
        image_processor=image_processor, tokenizer=CLIPTokenizer(vocab=vocabulary, merges=[])
    ).save_pretrained(directory)


@pytest.fixture(scope="session")
def sam3_concept_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Tiny random SAM 3 concept segmentation checkpoint with its processor.
    """
    directory: Path = tmp_path_factory.mktemp("sam3_concept")
    torch.manual_seed(0)
    save_sam3_concept(directory)
    return directory


def sam2_processor(input_size: int) -> Sam2Processor:
    image_processor: Sam2ImageProcessor = Sam2ImageProcessor(
        size={"height": input_size, "width": input_size}, mask_size={"height": 16, "width": 16}
    )
    return Sam2Processor(image_processor=image_processor)


@pytest.fixture(scope="session")
def sam_checkpoints(tmp_path_factory: pytest.TempPathFactory) -> dict[PromptableBackend, Path]:
    """
    Tiny random checkpoints of every SAM-family backend with their processors, by backend.
    """
    directory: Path = tmp_path_factory.mktemp("sam_checkpoints")
    savers: dict[PromptableBackend, Callable[[Path], None]] = {
        PromptableBackend.SAM: save_sam,
        PromptableBackend.SAM2: save_sam2,
        PromptableBackend.EDGETAM: save_edgetam,
        PromptableBackend.SAM3: save_sam3_tracker,
    }
    checkpoints: dict[PromptableBackend, Path] = {}
    for backend, save in savers.items():
        torch.manual_seed(0)
        checkpoints[backend] = directory / backend.value
        save(checkpoints[backend])
    return checkpoints
