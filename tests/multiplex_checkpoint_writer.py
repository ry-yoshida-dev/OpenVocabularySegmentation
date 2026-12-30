"""Tiny SAM 3.1 checkpoints with the file and tensor names Meta publishes."""

import re
from collections.abc import Mapping
from pathlib import Path

import torch

WEIGHTS_FILE: str = "sam3.1_multiplex.pt"

# Prefixes of transformers and of Meta, then the other names, replaced one after the other.
RENAMINGS: tuple[tuple[str, str], ...] = (
    (r"^detector_model\.vision_encoder\.backbone\.", "detector.backbone.vision_backbone.trunk."),
    (r"^detector_model\.vision_encoder\.neck\.fpn_layers\.", "detector.backbone.vision_backbone.convs."),
    (r"^tracker_neck\.fpn_layers\.", "detector.backbone.vision_backbone.interactive_convs."),
    (r"^detector_model\.text_encoder\.text_model\.encoder\.layers\.", "TEXT.encoder.transformer.resblocks."),
    (r"^detector_model\.text_encoder\.text_model\.final_layer_norm\.", "TEXT.encoder.ln_final."),
    (
        r"^detector_model\.text_encoder\.text_model\.embeddings\.position_embedding\.weight",
        "TEXT.encoder.positional_embedding",
    ),
    (r"^detector_model\.text_encoder\.text_model\.embeddings\.", "TEXT.encoder."),
    (r"^detector_model\.text_encoder\.text_projection\.weight", "TEXT.encoder.text_projection"),
    (r"^detector_model\.text_projection\.", "TEXT.resizer."),
    (r"^detector_model\.geometry_encoder\.layers\.", "detector.geometry_encoder.encode."),
    (r"^detector_model\.detr_(en|de)coder\.", r"detector.transformer.\1coder."),
    (r"^detector_model\.dot_product_scoring\.", "detector.dot_prod_scoring."),
    (r"^detector_model\.mask_decoder\.", "detector.segmentation_head."),
    (r"^detector_model\.", "detector."),
    (r"^tracker_model\.no_memory_embedding", "tracker.model.interactivity_no_mem_embed"),
    (r"^tracker_model\.(prompt_encoder|mask_decoder)\.", r"tracker.model.interactive_sam_\1."),
    (r"^TEXT\.", "detector.backbone.language_backbone."),
    # Vision backbone and feature pyramids.
    (r"trunk\.embeddings\.position_embeddings", "trunk.pos_embed"),
    (r"trunk\.embeddings\.patch_embeddings\.projection", "trunk.patch_embed.proj"),
    (r"trunk\.layer_norm\.", "trunk.ln_pre."),
    (r"trunk\.layers\.(\d+)\.layer_norm", r"trunk.blocks.\1.norm"),
    (r"trunk\.layers\.(\d+)\.attention\.o_proj", r"trunk.blocks.\1.attn.proj"),
    (r"trunk\.layers\.(\d+)\.attention\.", r"trunk.blocks.\1.attn."),
    (r"trunk\.layers\.", "trunk.blocks."),
    (r"convs\.0\.scale_layers\.0", "convs.0.dconv_2x2_0"),
    (r"convs\.0\.scale_layers\.2", "convs.0.dconv_2x2_1"),
    (r"convs\.1\.scale_layers\.0", "convs.1.dconv_2x2"),
    (r"(convs\.\d)\.proj1", r"\1.conv_1x1"),
    (r"(convs\.\d)\.proj2", r"\1.conv_3x3"),
    # Text encoder.
    (r"(resblocks\.\d+)\.self_attn", r"\1.attn"),
    (r"(resblocks\.\d+)\.layer_norm", r"\1.ln_"),
    (r"(resblocks\.\d+)\.mlp\.fc1", r"\1.mlp.c_fc"),
    (r"(resblocks\.\d+)\.mlp\.fc2", r"\1.mlp.c_proj"),
    # Geometry encoder, DETR encoder and decoder.
    (r"geometry_encoder\.vision_layer_norm", "geometry_encoder.img_pre_norm"),
    (r"geometry_encoder\.prompt_layer_norm", "geometry_encoder.norm"),
    (r"geometry_encoder\.output_layer_norm", "geometry_encoder.encode_norm"),
    (r"decoder\.output_layer_norm", "decoder.norm"),
    (r"decoder\.presence_layer_norm", "decoder.presence_token_out_norm"),
    (r"decoder\.presence_head\.", "decoder.presence_token_head."),
    (r"decoder\.box_head\.", "decoder.bbox_embed."),
    (r"decoder\.box_rpb_embed_", "decoder.boxRPB_embed_"),
    (r"(decoder\.layers\.\d+)\.vision_cross_attn_layer_norm", r"\1.norm1"),
    (r"(decoder\.layers\.\d+)\.text_cross_attn_layer_norm", r"\1.catext_norm"),
    (r"(decoder\.layers\.\d+)\.self_attn_layer_norm", r"\1.norm2"),
    (r"(decoder\.layers\.\d+)\.mlp_layer_norm", r"\1.norm3"),
    (r"(decoder\.layers\.\d+)\.vision_cross_attn", r"\1.cross_attn"),
    (r"(decoder\.layers\.\d+)\.text_cross_attn", r"\1.ca_text"),
    (r"((?:geometry_encoder\.encode|transformer\.encoder\.layers)\.\d+)\.cross_attn\.", r"\1.cross_attn_image."),
    (r"((?:geometry_encoder\.encode|transformer\.encoder\.layers)\.\d+)\.layer_norm", r"\1.norm"),
    (r"^(detector\.(?:geometry_encoder|transformer)\..*)\.mlp\.fc", r"\1.linear"),
    # Scoring and masks of the detector.
    (r"dot_prod_scoring\.text_mlp_out_norm", "dot_prod_scoring.prompt_mlp.out_norm"),
    (r"dot_prod_scoring\.text_", "dot_prod_scoring.prompt_"),
    (r"dot_prod_scoring\.query_proj", "dot_prod_scoring.hs_proj"),
    (r"segmentation_head\.mask_embedder", "segmentation_head.mask_predictor.mask_embed"),
    (r"segmentation_head\.instance_projection", "segmentation_head.instance_seg_head"),
    (r"segmentation_head\.semantic_projection", "segmentation_head.semantic_seg_head"),
    (r"segmentation_head\.prompt_cross_attn_norm", "segmentation_head.cross_attn_norm"),
    (r"segmentation_head\.prompt_cross_attn", "segmentation_head.cross_attend_prompt"),
    # Promptable segmentation.
    (r"shared_embedding\.positional_embedding", "pe_layer.positional_encoding_gaussian_matrix"),
    (r"mask_embed\.conv1", "mask_downscaling.0"),
    (r"mask_embed\.layer_norm1", "mask_downscaling.1"),
    (r"mask_embed\.conv2", "mask_downscaling.3"),
    (r"mask_embed\.layer_norm2", "mask_downscaling.4"),
    (r"mask_embed\.conv3", "mask_downscaling.6"),
    (r"upscale_conv1", "output_upscaling.0"),
    (r"upscale_layer_norm", "output_upscaling.1"),
    (r"upscale_conv2", "output_upscaling.3"),
    (r"^(tracker\..*)\.mlp\.proj_in", r"\1.mlp.lin1"),
    (r"^(tracker\..*)\.mlp\.proj_out", r"\1.mlp.lin2"),
    (r"^(tracker\..*)\.layers\.0\.(weight|bias)$", r"\1.layers.1.\2"),
    (r"^(tracker\..*)\.proj_in", r"\1.layers.0"),
    (r"^(tracker\..*)\.proj_out", r"\1.layers.2"),
    (r"transformer\.layer_norm_final_attn", "transformer.norm_final_attn"),
    (r"^(tracker\..*)\.layer_norm(\d)", r"\1.norm\2"),
    # Everywhere.
    (r"\.o_proj\.", ".out_proj."),
    (r"\.layer1\.", ".layers.0."),
    (r"\.layer2\.", ".layers.1."),
    (r"\.layer3\.", ".layers.2."),
)
# The same for the tracker, whose names in this package are those of ``MultiplexTrackerModel``.
TRACKER_RENAMINGS: tuple[tuple[str, str], ...] = (
    (r"^propagation\.neck\.fpn_layers\.", "detector.backbone.vision_backbone.propagation_convs."),
    *(pair for pair in RENAMINGS if pair[0].startswith(("convs", r"(convs"))),
    (r"^prompting\.mask_downsampling", "tracker.model.interactive_mask_downsample"),
    (r"^pointers\.propagated", "tracker.model.obj_ptr_proj"),
    (r"^pointers\.prompted", "tracker.model.interactive_obj_ptr_proj"),
    (r"^pointers\.absent", "tracker.model.no_obj_ptr_linear"),
    # Memory attention.
    (r"^propagation\.memory_attention\.age_codes", "tracker.model.maskmem_tpos_enc"),
    (r"^propagation\.memory_attention\.pointer_age_projection", "tracker.model.obj_ptr_tpos_proj"),
    (r"^propagation\.memory_attention\.", "tracker.model.transformer.encoder."),
    (r"\.self_(query|key|value|output)\.", r".self_attn_\1_proj."),
    (r"\.memory_(query|key|value|output)\.", r".cross_attn_\1_proj."),
    (r"\.image_(query|key)\.", r".image_cross_attn_\1_proj."),
    (r"_attn_(q|k|v)(?:uery|ey|alue)_proj", r"_attn_\1_proj"),
    (r"_attn_output_proj", "_attn_out_proj"),
    (r"\.feed_forward_in\.", ".linear1."),
    (r"\.feed_forward_out\.", ".linear2."),
    (r"\.self_norm\.", ".norm1."),
    (r"\.memory_norm\.", ".norm2."),
    (r"\.feed_forward_norm\.", ".norm3."),
    # Memory encoder.
    (r"^propagation\.memory_encoder\.absent_codes", "tracker.model.no_obj_embed_spatial"),
    (r"^propagation\.memory_encoder\.mask_downsampling", "tracker.model.maskmem_backbone.mask_downsampler.encoder"),
    (r"^propagation\.memory_encoder\.image_projection", "tracker.model.maskmem_backbone.pix_feat_proj"),
    (r"^propagation\.memory_encoder\.fuser", "tracker.model.maskmem_backbone.fuser"),
    (r"(fuser\.layers\.\d)\.scale", r"\1.gamma"),
    (r"(fuser\.layers\.\d)\.depthwise_conv", r"\1.dwconv"),
    (r"(fuser\.layers\.\d)\.layer_norm", r"\1.norm"),
    (r"(fuser\.layers\.\d)\.pointwise_conv", r"\1.pwconv"),
    # Mask decoder.
    (
        r"^propagation\.position_table\.positional_embedding",
        "tracker.model.image_pe_layer.positional_encoding_gaussian_matrix",
    ),
    (r"^propagation\.mask_decoder\.used_codes", "tracker.model.output_valid_embed"),
    (r"^propagation\.mask_decoder\.unused_codes", "tracker.model.output_invalid_embed"),
    (r"^propagation\.mask_decoder\.", "tracker.model.sam_mask_decoder."),
    (r"\.presence_tokens$", ".obj_score_token.weight"),
    (r"\.iou_tokens$", ".iou_token.weight"),
    (r"\.mask_tokens$", ".mask_tokens.weight"),
    (r"\.fine_projection", ".conv_s0"),
    (r"\.middle_projection", ".conv_s1"),
    (r"\.middle_upscaling", ".output_upscaling.0"),
    (r"\.middle_norm", ".output_upscaling.1"),
    (r"\.fine_upscaling", ".output_upscaling.3"),
    (r"\.mask_heads", ".output_hypernetworks_mlps"),
    (r"\.iou_head", ".iou_prediction_head"),
    (r"\.presence_head", ".pred_obj_score_head"),
    (r"sam_mask_decoder\.transformer\.(.*)\.o_proj", r"sam_mask_decoder.transformer.\1.out_proj"),
    *(pair for pair in RENAMINGS if pair[0].startswith((r"^(tracker\..*)", r"transformer\.layer_norm"))),
)
SPLIT_IN_META_TOO: str = "tracker."
UNUSED_TENSORS: dict[str, torch.Tensor] = {
    "detector.backbone.vision_backbone.trunk.blocks.0.attn.freqs_cis": torch.ones(4, 2, dtype=torch.complex64),
    "detector.geometry_encoder.points_direct_project.bias": torch.ones(2),
}


def tracker_tensors(weights: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Weights only the video tracker has, out of a ``MultiplexTrackerModel``, as Meta names them."""
    tensors: dict[str, torch.Tensor] = {}
    for name, weight in weights.items():
        if name.startswith(("prompting.promptable.", "prompting.pointers.", "propagation.pointers.")):
            continue
        for pattern, replacement in TRACKER_RENAMINGS:
            name = re.sub(pattern, replacement, name)
        tensors[name] = weight.detach().clone()
    return tensors


def meta_tensors(weights: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Weights of a ``Sam3VideoModel`` with three feature levels, without its memory, as Meta names and stacks them."""
    renamed: dict[str, torch.Tensor] = {}
    for name, weight in weights.items():
        if name.startswith("tracker_model.") and not re.match(
            r"tracker_model\.(prompt_encoder|mask_decoder|no_memory_embedding)", name
        ):
            continue
        for pattern, replacement in RENAMINGS:
            name = re.sub(pattern, replacement, name)
        renamed[name] = weight.detach().clone()
    tensors: dict[str, torch.Tensor] = dict(UNUSED_TENSORS)
    for name, weight in renamed.items():
        if name.endswith(".point_embed.weight"):
            for label, row in enumerate(weight.chunk(len(weight))):
                tensors[name.replace("point_embed.weight", f"point_embeddings.{label}.weight")] = row.clone()
        elif name.endswith("trunk.pos_embed"):
            tensors[name] = torch.cat([torch.full_like(weight[:, :1], 9.0), weight], dim=1)
        elif name.endswith("encoder.text_projection"):
            tensors[name] = weight.T.contiguous()
        elif ".q_proj." in name and not name.startswith(SPLIT_IN_META_TOO):
            stacked: torch.Tensor = torch.cat([renamed[name.replace("q_proj", f"{kind}_proj")] for kind in "qkv"])
            is_vision: bool = ".trunk." in name
            tensors[name.replace("q_proj.", "qkv." if is_vision else "in_proj_")] = stacked
        elif re.search(r"\.[kv]_proj\.", name) and not name.startswith(SPLIT_IN_META_TOO):
            continue
        else:
            tensors[name] = weight
    return tensors


def write_multiplex_weights(
    directory: Path, weights: Mapping[str, torch.Tensor], tracker_weights: Mapping[str, torch.Tensor]
) -> None:
    """Pickle the weights of a ``Sam3VideoModel`` with three feature levels and of the tracker as Meta does."""
    torch.save(meta_tensors(weights) | tracker_tensors(tracker_weights), directory / WEIGHTS_FILE)
