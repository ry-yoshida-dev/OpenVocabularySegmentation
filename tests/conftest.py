import json
import string
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from geometry import Box2DFormat, Boxes2D
from multiplex_checkpoint_writer import write_multiplex_weights
from PIL import Image
from transformers import (
    BartTokenizer,
    CLIPImageProcessor,
    CLIPTextConfig,
    CLIPTokenizer,
    EdgeTamConfig,
    EdgeTamModel,
    EdgeTamVideoConfig,
    EdgeTamVideoModel,
    Florence2Config,
    Florence2ForConditionalGeneration,
    Florence2Processor,
    Sam2Config,
    Sam2ImageProcessor,
    Sam2Model,
    Sam2Processor,
    Sam2VideoConfig,
    Sam2VideoModel,
    Sam2VideoProcessor,
    Sam2VideoVideoProcessor,
    Sam3Config,
    Sam3ImageProcessor,
    Sam3Model,
    Sam3Processor,
    Sam3TrackerConfig,
    Sam3TrackerModel,
    Sam3TrackerProcessor,
    Sam3TrackerVideoConfig,
    Sam3TrackerVideoModel,
    Sam3TrackerVideoProcessor,
    Sam3VideoConfig,
    Sam3VideoModel,
    Sam3VideoProcessor,
    SamConfig,
    SamImageProcessor,
    SamModel,
    SamProcessor,
)
from transformers.models.sam.configuration_sam import SamMaskDecoderConfig, SamPromptEncoderConfig, SamVisionConfig

from open_vocabulary_segmentation import (
    ObjectTrackerBackend,
    Prompt,
    PromptableBackend,
    TextQuery,
    VisualQuery,
    VisualReference,
)
from open_vocabulary_segmentation.backends.sam.models.sam3.multiplex_tracker.network import MultiplexTrackerModel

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
# Width of the tiny video trackers: their memory is 64 channels wide whatever the configuration, and object pointers
# split into width / 64 tokens.
VIDEO_HIDDEN_SIZE: int = 128
VIDEO_MASK_DECODER_CONFIG: dict[str, object] = {
    **MASK_DECODER_CONFIG,
    "hidden_size": VIDEO_HIDDEN_SIZE,
    "iou_head_hidden_dim": VIDEO_HIDDEN_SIZE,
}
VIDEO_MEMORY_CONFIG: dict[str, object] = {
    "memory_attention_hidden_size": VIDEO_HIDDEN_SIZE,
    "memory_attention_num_layers": 2,
    "memory_attention_rope_feat_sizes": SAM2_FEATURE_SIZES[-1],
    "memory_encoder_hidden_size": VIDEO_HIDDEN_SIZE,
    "memory_encoder_output_channels": 64,
    "mask_downsampler_embed_dim": VIDEO_HIDDEN_SIZE,
    "memory_fuser_embed_dim": VIDEO_HIDDEN_SIZE,
    "memory_fuser_intermediate_dim": 64,
    "num_maskmem": 3,
    "max_object_pointers_in_encoder": 4,
}
# Masks of the tiny SAM 3 video model at its 16-cell resolution, every detection kept and tracked without a hot start.
SAM3_SCALE_FACTORS: tuple[float, ...] = (4.0, 2.0, 1.0, 0.5)
SAM3_VIDEO_CONFIG: dict[str, object] = {
    "low_res_mask_size": 16,
    "hotstart_delay": 0,
    "score_threshold_detection": 0.0,
    "new_det_thresh": 0.0,
}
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


def sam2_vision_config(hidden_size: int = DECODER_HIDDEN_SIZE) -> dict[str, object]:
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
    return {
        "backbone_config": backbone,
        "backbone_channel_list": [64, 32, 16, 8],
        "backbone_feature_sizes": SAM2_FEATURE_SIZES,
        "fpn_hidden_size": hidden_size,
    }


def save_sam2(directory: Path) -> None:
    randomized(
        Sam2Model(
            Sam2Config(
                vision_config=sam2_vision_config(),
                prompt_encoder_config=sam2_prompt_encoder_config(SAM_INPUT_SIZE, 16),
                mask_decoder_config=MASK_DECODER_CONFIG,
            )
        )
    ).save_pretrained(directory)
    sam2_processor(SAM_INPUT_SIZE).save_pretrained(directory)


def edgetam_vision_config(hidden_size: int = DECODER_HIDDEN_SIZE) -> dict[str, object]:
    backbone: dict[str, object] = {
        "model_type": "timm_wrapper",
        "architecture": "repvit_m1",
        "model_args": {"in_chans": 3, "features_only": True, "out_indices": [0, 1, 2, 3]},
        "num_classes": 2,
    }
    return {
        "model_type": "edgetam_vision_model",
        "backbone_config": backbone,
        "backbone_channel_list": [384, 192, 96, 48],
        "backbone_feature_sizes": SAM2_FEATURE_SIZES,
        "fpn_hidden_size": hidden_size,
    }


def save_edgetam(directory: Path) -> None:
    randomized(
        EdgeTamModel(
            EdgeTamConfig(
                vision_config=edgetam_vision_config(),
                prompt_encoder_config=sam2_prompt_encoder_config(SAM_INPUT_SIZE, 16),
                mask_decoder_config=MASK_DECODER_CONFIG,
            )
        )
    ).save_pretrained(directory)
    sam2_processor(SAM_INPUT_SIZE).save_pretrained(directory)


def sam3_vision_config(hidden_size: int = DECODER_HIDDEN_SIZE) -> dict[str, object]:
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
        "fpn_hidden_size": hidden_size,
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


def sam3_vocabulary() -> dict[str, int]:
    """Vocabulary of single lowercase letters, with CLIP's start and end tokens."""
    vocabulary: dict[str, int] = {"<|startoftext|>": 0, "<|endoftext|>": 1}
    for letter in string.ascii_lowercase:
        vocabulary[letter] = len(vocabulary)
        vocabulary[f"{letter}</w>"] = len(vocabulary)
    return vocabulary


def sam3_detector_config(hidden_size: int, query_count: int = 8) -> Sam3Config:
    """Tiny SAM 3 detector of the given width and number of object queries, with a CLIP text encoder over
    ``sam3_vocabulary``."""
    layers: dict[str, object] = {"hidden_size": hidden_size, "num_attention_heads": 2, "intermediate_size": 64}
    text_config: CLIPTextConfig = CLIPTextConfig(
        vocab_size=len(sam3_vocabulary()),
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
    return Sam3Config(
        vision_config=sam3_vision_config(hidden_size),
        text_config=text_config.to_dict(),
        geometry_encoder_config={**layers, "num_layers": 1},
        detr_encoder_config={**layers, "num_layers": 1},
        detr_decoder_config={**layers, "num_layers": 2, "num_queries": query_count},
        mask_decoder_config={"hidden_size": hidden_size, "num_attention_heads": 2},
    )


def sam3_image_processor() -> Sam3ImageProcessor:
    return Sam3ImageProcessor(
        size={"height": SAM3_INPUT_SIZE, "width": SAM3_INPUT_SIZE}, mask_size={"height": 16, "width": 16}
    )


def save_sam3_concept(directory: Path) -> None:
    """
    Save a tiny random SAM 3 detector, with a tokenizer of single lowercase letters and an image processor at
    ``SAM3_INPUT_SIZE``.
    """
    randomized(Sam3Model(sam3_detector_config(DECODER_HIDDEN_SIZE))).save_pretrained(directory)
    Sam3Processor(
        image_processor=sam3_image_processor(), tokenizer=CLIPTokenizer(vocab=sam3_vocabulary(), merges=[])
    ).save_pretrained(directory)


def sam3_video_config(scale_factors: tuple[float, ...]) -> Sam3VideoConfig:
    """
    Tiny SAM 3 video model, its detector and tracker as wide as ``VIDEO_HIDDEN_SIZE`` with the given feature levels,
    detecting every query from the first frame (``SAM3_VIDEO_CONFIG``).
    """
    vision: dict[str, object] = {**sam3_vision_config(VIDEO_HIDDEN_SIZE), "scale_factors": list(scale_factors)}
    detector: dict[str, object] = sam3_detector_config(VIDEO_HIDDEN_SIZE, query_count=1).to_dict()
    tracker: dict[str, object] = {
        **VIDEO_MEMORY_CONFIG,
        "vision_config": vision,
        "prompt_encoder_config": video_prompt_encoder_config(SAM3_INPUT_SIZE, 14),
        "mask_decoder_config": VIDEO_MASK_DECODER_CONFIG,
        "image_size": SAM3_INPUT_SIZE,
        "memory_attention_feed_forward_hidden_size": 64,
    }
    return Sam3VideoConfig.from_dict(
        {**SAM3_VIDEO_CONFIG, "detector_config": {**detector, "vision_config": vision}, "tracker_config": tracker}
    )


def save_sam3_video_processor(directory: Path) -> None:
    Sam3VideoProcessor(
        image_processor=sam3_image_processor(),
        video_processor=Sam2VideoVideoProcessor(size={"height": SAM3_INPUT_SIZE, "width": SAM3_INPUT_SIZE}),
        tokenizer=CLIPTokenizer(vocab=sam3_vocabulary(), merges=[]),
    ).save_pretrained(directory)


def save_sam3_video(directory: Path) -> None:
    """Save a tiny random SAM 3 video model with its processor."""
    randomized(Sam3VideoModel(sam3_video_config(SAM3_SCALE_FACTORS))).save_pretrained(directory)
    save_sam3_video_processor(directory)


@pytest.fixture(scope="session")
def sam31_reference() -> Sam3VideoModel:
    """
    Tiny random SAM 3 video model with the three feature levels of SAM 3.1.
    """
    model: Sam3VideoModel = randomized(Sam3VideoModel(sam3_video_config(SAM3_SCALE_FACTORS[:3])))
    # One table of the promptable heads encodes the prompts and the image positions.
    prompt_table: torch.nn.Module = model.get_submodule("tracker_model.prompt_encoder.shared_embedding")
    model.get_submodule("tracker_model.shared_image_embedding").load_state_dict(prompt_table.state_dict())
    return model


@pytest.fixture(scope="session")
def sam31_tracker_reference() -> MultiplexTrackerModel:
    """
    Tiny random video tracker of SAM 3.1; its promptable model is not that of ``sam31_reference``.
    """
    config: Sam3TrackerVideoConfig = cast(
        Sam3TrackerVideoConfig, sam3_video_config(SAM3_SCALE_FACTORS[:3]).tracker_config
    )
    return randomized(MultiplexTrackerModel(config, Sam3TrackerModel(cast(Sam3TrackerConfig, config))))


@pytest.fixture(scope="session")
def sam31_checkpoint(
    tmp_path_factory: pytest.TempPathFactory,
    sam31_reference: Sam3VideoModel,
    sam31_tracker_reference: MultiplexTrackerModel,
) -> Path:
    """
    Weights of ``sam31_reference`` and ``sam31_tracker_reference`` as Meta publishes SAM 3.1: its own pickle next to
    the configuration of SAM 3.
    """
    directory: Path = tmp_path_factory.mktemp("sam31")
    write_multiplex_weights(directory, sam31_reference.state_dict(), sam31_tracker_reference.state_dict())
    sam3_video_config(SAM3_SCALE_FACTORS).save_pretrained(directory)
    save_sam3_video_processor(directory)
    return directory


@pytest.fixture(scope="session")
def sam3_video_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Tiny random SAM 3 video checkpoint with its processor.
    """
    directory: Path = tmp_path_factory.mktemp("sam3_video")
    torch.manual_seed(0)
    save_sam3_video(directory)
    return directory


@pytest.fixture(scope="session")
def sam3_concept_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Tiny random SAM 3 concept segmentation checkpoint with its processor.
    """
    directory: Path = tmp_path_factory.mktemp("sam3_concept")
    torch.manual_seed(0)
    save_sam3_concept(directory)
    return directory


def video_prompt_encoder_config(input_size: int, patch_size: int) -> dict[str, object]:
    return {**sam2_prompt_encoder_config(input_size, patch_size), "hidden_size": VIDEO_HIDDEN_SIZE}


def save_sam2_video(directory: Path) -> None:
    randomized(
        Sam2VideoModel(
            Sam2VideoConfig.from_dict(
                {
                    **VIDEO_MEMORY_CONFIG,
                    "vision_config": sam2_vision_config(VIDEO_HIDDEN_SIZE),
                    "prompt_encoder_config": video_prompt_encoder_config(SAM_INPUT_SIZE, 16),
                    "mask_decoder_config": VIDEO_MASK_DECODER_CONFIG,
                    "image_size": SAM_INPUT_SIZE,
                    "memory_attention_feed_forward_hidden_size": 64,
                }
            )
        )
    ).save_pretrained(directory)
    Sam2VideoProcessor(
        image_processor=sam2_processor(SAM_INPUT_SIZE).image_processor,
        video_processor=Sam2VideoVideoProcessor(size={"height": SAM_INPUT_SIZE, "width": SAM_INPUT_SIZE}),
    ).save_pretrained(directory)


def save_sam3_tracker_video(directory: Path) -> None:
    randomized(
        Sam3TrackerVideoModel(
            Sam3TrackerVideoConfig.from_dict(
                {
                    **VIDEO_MEMORY_CONFIG,
                    "vision_config": sam3_vision_config(VIDEO_HIDDEN_SIZE),
                    "prompt_encoder_config": video_prompt_encoder_config(SAM3_INPUT_SIZE, 14),
                    "mask_decoder_config": VIDEO_MASK_DECODER_CONFIG,
                    "image_size": SAM3_INPUT_SIZE,
                    "memory_attention_feed_forward_hidden_size": 64,
                }
            )
        )
    ).save_pretrained(directory)
    Sam3TrackerVideoProcessor(
        image_processor=sam2_processor(SAM3_INPUT_SIZE).image_processor,
        video_processor=Sam2VideoVideoProcessor(size={"height": SAM3_INPUT_SIZE, "width": SAM3_INPUT_SIZE}),
    ).save_pretrained(directory)


def save_edgetam_video(directory: Path) -> None:
    randomized(
        EdgeTamVideoModel(
            EdgeTamVideoConfig.from_dict(
                {
                    **VIDEO_MEMORY_CONFIG,
                    "vision_config": edgetam_vision_config(VIDEO_HIDDEN_SIZE),
                    "prompt_encoder_config": video_prompt_encoder_config(SAM_INPUT_SIZE, 16),
                    "mask_decoder_config": VIDEO_MASK_DECODER_CONFIG,
                    "image_size": SAM_INPUT_SIZE,
                    "memory_attention_mlp_hidden_size": 64,
                    "memory_attention_rope_k_sizes": [2, 2],
                    "perceiver_resampler_num_latents": 4,
                    "perceiver_resampler_num_latents_2d": 4,
                    "perceiver_resampler_mlp_intermediate_size": 64,
                    "perceiver_resampler_num_layers": 1,
                }
            )
        )
    ).save_pretrained(directory)
    Sam2VideoProcessor(
        image_processor=sam2_processor(SAM_INPUT_SIZE).image_processor,
        video_processor=Sam2VideoVideoProcessor(size={"height": SAM_INPUT_SIZE, "width": SAM_INPUT_SIZE}),
    ).save_pretrained(directory)


@pytest.fixture(scope="session")
def tracker_checkpoints(tmp_path_factory: pytest.TempPathFactory) -> dict[ObjectTrackerBackend, Path]:
    """
    Tiny random video checkpoints of every tracker backend with their processors, by backend.
    """
    directory: Path = tmp_path_factory.mktemp("tracker_checkpoints")
    savers: dict[ObjectTrackerBackend, Callable[[Path], None]] = {
        ObjectTrackerBackend.SAM2: save_sam2_video,
        ObjectTrackerBackend.SAM3: save_sam3_tracker_video,
        ObjectTrackerBackend.EDGETAM: save_edgetam_video,
    }
    checkpoints: dict[ObjectTrackerBackend, Path] = {}
    for backend, save in savers.items():
        torch.manual_seed(0)
        checkpoints[backend] = directory / backend.value
        save(checkpoints[backend])
    return checkpoints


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


@pytest.fixture(scope="session")
def florence2_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Tiny random Florence-2 checkpoint with its processor, whose vocabulary is mostly location tokens, so that the random
    model writes boxes and polygons.
    """
    directory: Path = tmp_path_factory.mktemp("florence2")
    tokens: list[str] = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", "\u0120", ".", *string.ascii_letters]
    vocabulary_path: Path = directory / "vocab.json"
    merges_path: Path = directory / "merges.txt"
    vocabulary_path.write_text(json.dumps({token: index for index, token in enumerate(tokens)}), encoding="utf-8")
    merges_path.write_text("#version: 0.2\n", encoding="utf-8")
    tokenizer: BartTokenizer = BartTokenizer(
        vocab=str(vocabulary_path), merges=str(merges_path), extra_special_tokens={"image_token": "<image>"}
    )
    tokenizer.add_tokens([f"<loc_{index}>" for index in range(1000)])
    torch.manual_seed(0)
    Florence2ForConditionalGeneration(
        Florence2Config.from_dict(
            {
                "vision_config": {
                    "model_type": "florence_vision",
                    "depths": [1, 1, 1, 1],
                    "embed_dim": [8, 16, 32, 32],
                    "num_heads": [1, 2, 2, 2],
                    "num_groups": [1, 2, 2, 2],
                    "projection_dim": 32,
                    "window_size": 4,
                },
                "text_config": {
                    "model_type": "bart",
                    "vocab_size": len(tokenizer),
                    "d_model": 32,
                    "encoder_layers": 1,
                    "decoder_layers": 1,
                    "encoder_ffn_dim": 32,
                    "decoder_ffn_dim": 32,
                    "encoder_attention_heads": 2,
                    "decoder_attention_heads": 2,
                    "init_std": 0.6,
                },
                "image_token_id": tokenizer.convert_tokens_to_ids("<image>"),
                "pad_token_id": 1,
                "bos_token_id": 0,
                "eos_token_id": 2,
                "decoder_start_token_id": 2,
            }
        )
    ).save_pretrained(directory)
    size: dict[str, int] = {"height": 64, "width": 64}
    # A 64 pixel image leaves a 2x2 feature map, to which the model adds the average of its patches.
    image_processor: CLIPImageProcessor = cast(
        CLIPImageProcessor,
        CLIPImageProcessor.from_dict({"size": size, "do_center_crop": False, "image_seq_length": 5}),
    )
    Florence2Processor(image_processor, tokenizer).save_pretrained(directory)
    return directory
