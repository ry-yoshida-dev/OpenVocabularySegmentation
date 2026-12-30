"""
Names of the tensors of Meta's SAM 3.1 checkpoint, and of the same weights in the ``transformers`` checkpoint of SAM 3.

The targets are the names ``facebook/sam3`` is published with, which ``transformers`` maps to its models itself.
"""

from .tensor_layout import TensorLayout
from .tensor_rule import TensorRule

VISION_RULES: tuple[TensorRule, ...] = (
    TensorRule(
        "detector.backbone.vision_backbone.trunk.pos_embed",
        ("detector_model.vision_encoder.backbone.embeddings.position_embeddings",),
        TensorLayout.CLASS_TOKEN_FIRST,
    ),
    TensorRule.renamed(
        "detector.backbone.vision_backbone.trunk.patch_embed.proj.weight",
        "detector_model.vision_encoder.backbone.embeddings.patch_embeddings.projection.weight",
    ),
    TensorRule.renamed(
        "detector.backbone.vision_backbone.trunk.ln_pre.{kind}",
        "detector_model.vision_encoder.backbone.layer_norm.{kind}",
    ),
    TensorRule.renamed(
        "detector.backbone.vision_backbone.trunk.blocks.{layer}.norm{norm}.{kind}",
        "detector_model.vision_encoder.backbone.layers.{layer}.layer_norm{norm}.{kind}",
    ),
    TensorRule.projections(
        "detector.backbone.vision_backbone.trunk.blocks.{layer}.attn.qkv.{kind}",
        "detector_model.vision_encoder.backbone.layers.{layer}.attention.{projection}.{kind}",
    ),
    TensorRule.renamed(
        "detector.backbone.vision_backbone.trunk.blocks.{layer}.attn.proj.{kind}",
        "detector_model.vision_encoder.backbone.layers.{layer}.attention.o_proj.{kind}",
    ),
    TensorRule.renamed(
        "detector.backbone.vision_backbone.trunk.blocks.{layer}.mlp.{linear}.{kind}",
        "detector_model.vision_encoder.backbone.layers.{layer}.mlp.{linear}.{kind}",
    ),
)
"""Image backbone, which the detector and the tracker share."""

NECK_RULES: tuple[TensorRule, ...] = tuple(
    TensorRule.renamed(
        f"detector.backbone.vision_backbone.{source_neck}.{{level}}.{source}.{{kind}}",
        f"{target_neck}.fpn_layers.{{level}}.{target}.{{kind}}",
    )
    for source_neck, target_neck in (
        ("convs", "detector_model.vision_encoder.neck"),
        ("interactive_convs", "tracker_neck"),
    )
    for source, target in (
        ("dconv_2x2", "scale_layers.0"),
        ("dconv_2x2_0", "scale_layers.0"),
        ("dconv_2x2_1", "scale_layers.2"),
        ("conv_1x1", "proj1"),
        ("conv_3x3", "proj2"),
    )
)
"""Feature pyramids of the detector and of promptable segmentation."""

TEXT_RULES: tuple[TensorRule, ...] = (
    TensorRule.renamed(
        "detector.backbone.language_backbone.encoder.token_embedding.weight",
        "detector_model.text_encoder.text_model.embeddings.token_embedding.weight",
    ),
    TensorRule.renamed(
        "detector.backbone.language_backbone.encoder.positional_embedding",
        "detector_model.text_encoder.text_model.embeddings.position_embedding.weight",
    ),
    TensorRule.renamed(
        "detector.backbone.language_backbone.encoder.ln_final.{kind}",
        "detector_model.text_encoder.text_model.final_layer_norm.{kind}",
    ),
    TensorRule(
        "detector.backbone.language_backbone.encoder.text_projection",
        ("detector_model.text_encoder.text_projection.weight",),
        TensorLayout.TRANSPOSED,
    ),
    TensorRule.projections(
        "detector.backbone.language_backbone.encoder.transformer.resblocks.{layer}.attn.in_proj_{kind}",
        "detector_model.text_encoder.text_model.encoder.layers.{layer}.self_attn.{projection}.{kind}",
    ),
    TensorRule.renamed(
        "detector.backbone.language_backbone.encoder.transformer.resblocks.{layer}.attn.out_proj.{kind}",
        "detector_model.text_encoder.text_model.encoder.layers.{layer}.self_attn.out_proj.{kind}",
    ),
    TensorRule.renamed(
        "detector.backbone.language_backbone.encoder.transformer.resblocks.{layer}.ln_{norm}.{kind}",
        "detector_model.text_encoder.text_model.encoder.layers.{layer}.layer_norm{norm}.{kind}",
    ),
    TensorRule.renamed(
        "detector.backbone.language_backbone.encoder.transformer.resblocks.{layer}.mlp.c_fc.{kind}",
        "detector_model.text_encoder.text_model.encoder.layers.{layer}.mlp.fc1.{kind}",
    ),
    TensorRule.renamed(
        "detector.backbone.language_backbone.encoder.transformer.resblocks.{layer}.mlp.c_proj.{kind}",
        "detector_model.text_encoder.text_model.encoder.layers.{layer}.mlp.fc2.{kind}",
    ),
    TensorRule.renamed(
        "detector.backbone.language_backbone.resizer.{kind}",
        "detector_model.text_projection.{kind}",
    ),
)
"""Text encoder."""

FUSION_LAYER_RULES: tuple[TensorRule, ...] = tuple(
    rule
    for source, target in (
        ("detector.geometry_encoder.encode.{layer}", "detector_model.geometry_encoder.layers.{layer}"),
        ("detector.transformer.encoder.layers.{layer}", "detector_model.detr_encoder.layers.{layer}"),
    )
    for rule in (
        TensorRule.projections(f"{source}.self_attn.in_proj_{{kind}}", f"{target}.self_attn.{{projection}}.{{kind}}"),
        TensorRule.renamed(f"{source}.self_attn.out_proj.{{kind}}", f"{target}.self_attn.o_proj.{{kind}}"),
        TensorRule.projections(
            f"{source}.cross_attn_image.in_proj_{{kind}}", f"{target}.cross_attn.{{projection}}.{{kind}}"
        ),
        TensorRule.renamed(f"{source}.cross_attn_image.out_proj.{{kind}}", f"{target}.cross_attn.o_proj.{{kind}}"),
        TensorRule.renamed(f"{source}.linear{{linear}}.{{kind}}", f"{target}.mlp.fc{{linear}}.{{kind}}"),
        TensorRule.renamed(f"{source}.norm{{norm}}.{{kind}}", f"{target}.layer_norm{{norm}}.{{kind}}"),
    )
)
"""Layers of the geometry encoder and of the DETR encoder, which are built alike."""

GEOMETRY_RULES: tuple[TensorRule, ...] = (
    *(
        TensorRule.renamed(
            f"detector.geometry_encoder.{name}.{{kind}}", f"detector_model.geometry_encoder.{name}.{{kind}}"
        )
        for name in (
            "boxes_direct_project",
            "boxes_pool_project",
            "boxes_pos_enc_project",
            "cls_embed",
            "final_proj",
            "label_embed",
        )
    ),
    TensorRule.renamed(
        "detector.geometry_encoder.img_pre_norm.{kind}", "detector_model.geometry_encoder.vision_layer_norm.{kind}"
    ),
    TensorRule.renamed(
        "detector.geometry_encoder.norm.{kind}", "detector_model.geometry_encoder.prompt_layer_norm.{kind}"
    ),
    TensorRule.renamed(
        "detector.geometry_encoder.encode_norm.{kind}", "detector_model.geometry_encoder.output_layer_norm.{kind}"
    ),
)
"""Geometry encoder without its layers."""

DECODER_RULES: tuple[TensorRule, ...] = (
    *(
        TensorRule.renamed(f"detector.transformer.decoder.{source}", f"detector_model.detr_decoder.{target}")
        for source, target in (
            ("query_embed.weight", "query_embed.weight"),
            ("reference_points.weight", "reference_points.weight"),
            ("presence_token.weight", "presence_token.weight"),
            ("norm.{kind}", "output_layer_norm.{kind}"),
            ("presence_token_out_norm.{kind}", "presence_layer_norm.{kind}"),
            ("presence_token_head.layers.0.{kind}", "presence_head.layer1.{kind}"),
            ("presence_token_head.layers.1.{kind}", "presence_head.layer2.{kind}"),
            ("presence_token_head.layers.2.{kind}", "presence_head.layer3.{kind}"),
            ("bbox_embed.layers.0.{kind}", "box_head.layer1.{kind}"),
            ("bbox_embed.layers.1.{kind}", "box_head.layer2.{kind}"),
            ("bbox_embed.layers.2.{kind}", "box_head.layer3.{kind}"),
            ("ref_point_head.layers.0.{kind}", "ref_point_head.layer1.{kind}"),
            ("ref_point_head.layers.1.{kind}", "ref_point_head.layer2.{kind}"),
            ("boxRPB_embed_{axis}.layers.0.{kind}", "box_rpb_embed_{axis}.layer1.{kind}"),
            ("boxRPB_embed_{axis}.layers.1.{kind}", "box_rpb_embed_{axis}.layer2.{kind}"),
            ("layers.{layer}.linear{linear}.{kind}", "layers.{layer}.mlp.fc{linear}.{kind}"),
            ("layers.{layer}.norm1.{kind}", "layers.{layer}.vision_cross_attn_layer_norm.{kind}"),
            ("layers.{layer}.catext_norm.{kind}", "layers.{layer}.text_cross_attn_layer_norm.{kind}"),
            ("layers.{layer}.norm2.{kind}", "layers.{layer}.self_attn_layer_norm.{kind}"),
            ("layers.{layer}.norm3.{kind}", "layers.{layer}.mlp_layer_norm.{kind}"),
        )
    ),
    *(
        rule
        for source, target in (
            ("self_attn", "self_attn"),
            ("ca_text", "text_cross_attn"),
            ("cross_attn", "vision_cross_attn"),
        )
        for rule in (
            TensorRule.projections(
                f"detector.transformer.decoder.layers.{{layer}}.{source}.in_proj_{{kind}}",
                f"detector_model.detr_decoder.layers.{{layer}}.{target}.{{projection}}.{{kind}}",
            ),
            TensorRule.renamed(
                f"detector.transformer.decoder.layers.{{layer}}.{source}.out_proj.{{kind}}",
                f"detector_model.detr_decoder.layers.{{layer}}.{target}.o_proj.{{kind}}",
            ),
        )
    ),
)
"""DETR decoder with its box and presence heads."""

SCORING_RULES: tuple[TensorRule, ...] = tuple(
    TensorRule.renamed(f"detector.dot_prod_scoring.{source}.{{kind}}", f"detector_model.dot_product_scoring.{target}")
    for source, target in (
        ("prompt_mlp.layers.0", "text_mlp.layer1.{kind}"),
        ("prompt_mlp.layers.1", "text_mlp.layer2.{kind}"),
        ("prompt_mlp.out_norm", "text_mlp_out_norm.{kind}"),
        ("prompt_proj", "text_proj.{kind}"),
        ("hs_proj", "query_proj.{kind}"),
    )
)
"""Scoring of the object queries against the prompt."""

MASK_RULES: tuple[TensorRule, ...] = (
    TensorRule.renamed(
        "detector.segmentation_head.pixel_decoder.{part}.{level}.{kind}",
        "detector_model.mask_decoder.pixel_decoder.{part}.{level}.{kind}",
    ),
    TensorRule.renamed(
        "detector.segmentation_head.mask_predictor.mask_embed.layers.{layer}.{kind}",
        "detector_model.mask_decoder.mask_embedder.layers.{layer}.{kind}",
    ),
    TensorRule.renamed(
        "detector.segmentation_head.instance_seg_head.{kind}",
        "detector_model.mask_decoder.instance_projection.{kind}",
    ),
    TensorRule.renamed(
        "detector.segmentation_head.semantic_seg_head.{kind}",
        "detector_model.mask_decoder.semantic_projection.{kind}",
    ),
    TensorRule.projections(
        "detector.segmentation_head.cross_attend_prompt.in_proj_{kind}",
        "detector_model.mask_decoder.prompt_cross_attn.{projection}.{kind}",
    ),
    TensorRule.renamed(
        "detector.segmentation_head.cross_attend_prompt.out_proj.{kind}",
        "detector_model.mask_decoder.prompt_cross_attn.o_proj.{kind}",
    ),
    TensorRule.renamed(
        "detector.segmentation_head.cross_attn_norm.{kind}",
        "detector_model.mask_decoder.prompt_cross_attn_norm.{kind}",
    ),
)
"""Instance and semantic masks of the detector."""

INTERACTIVE_PROMPT_RULES: tuple[TensorRule, ...] = (
    TensorRule.renamed("tracker.model.interactivity_no_mem_embed", "tracker_model.no_memory_embedding"),
    TensorRule.renamed(
        "tracker.model.interactive_sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix",
        "tracker_model.prompt_encoder.shared_embedding.positional_embedding",
        "tracker_model.shared_image_embedding.positional_embedding",
    ),
    TensorRule(
        "tracker.model.interactive_sam_prompt_encoder.point_embeddings.{label}.weight",
        ("tracker_model.prompt_encoder.point_embed.weight",),
        TensorLayout.ROWS,
    ),
    *(
        TensorRule.renamed(
            f"tracker.model.interactive_sam_prompt_encoder.{source}", f"tracker_model.prompt_encoder.{target}"
        )
        for source, target in (
            ("no_mask_embed.weight", "no_mask_embed.weight"),
            ("not_a_point_embed.weight", "not_a_point_embed.weight"),
            ("mask_downscaling.0.{kind}", "mask_embed.conv1.{kind}"),
            ("mask_downscaling.1.{kind}", "mask_embed.layer_norm1.{kind}"),
            ("mask_downscaling.3.{kind}", "mask_embed.conv2.{kind}"),
            ("mask_downscaling.4.{kind}", "mask_embed.layer_norm2.{kind}"),
            ("mask_downscaling.6.{kind}", "mask_embed.conv3.{kind}"),
        )
    ),
)
"""Prompt encoder of promptable segmentation, and what stands for the memory of an image without past frames."""

INTERACTIVE_DECODER_RULES: tuple[TensorRule, ...] = (
    *(
        TensorRule.renamed(
            f"tracker.model.interactive_sam_mask_decoder.{source}", f"tracker_model.mask_decoder.{target}"
        )
        for source, target in (
            ("iou_token.weight", "iou_token.weight"),
            ("mask_tokens.weight", "mask_tokens.weight"),
            ("obj_score_token.weight", "obj_score_token.weight"),
            ("conv_s0.{kind}", "conv_s0.{kind}"),
            ("conv_s1.{kind}", "conv_s1.{kind}"),
            ("output_upscaling.0.{kind}", "upscale_conv1.{kind}"),
            ("output_upscaling.1.{kind}", "upscale_layer_norm.{kind}"),
            ("output_upscaling.3.{kind}", "upscale_conv2.{kind}"),
            ("transformer.norm_final_attn.{kind}", "transformer.layer_norm_final_attn.{kind}"),
            ("transformer.layers.{layer}.norm{norm}.{kind}", "transformer.layers.{layer}.layer_norm{norm}.{kind}"),
            ("transformer.layers.{layer}.mlp.lin1.{kind}", "transformer.layers.{layer}.mlp.proj_in.{kind}"),
            ("transformer.layers.{layer}.mlp.lin2.{kind}", "transformer.layers.{layer}.mlp.proj_out.{kind}"),
        )
    ),
    *(
        TensorRule.renamed(
            f"tracker.model.interactive_sam_mask_decoder.transformer.{attention}.{source}.{{kind}}",
            f"tracker_model.mask_decoder.transformer.{attention}.{target}.{{kind}}",
        )
        for attention in (
            "final_attn_token_to_image",
            "layers.{layer}.self_attn",
            "layers.{layer}.cross_attn_token_to_image",
            "layers.{layer}.cross_attn_image_to_token",
        )
        for source, target in (
            ("q_proj", "q_proj"),
            ("k_proj", "k_proj"),
            ("v_proj", "v_proj"),
            ("out_proj", "o_proj"),
        )
    ),
    *(
        TensorRule.renamed(
            f"tracker.model.interactive_sam_mask_decoder.{head}.layers.{source}.{{kind}}",
            f"tracker_model.mask_decoder.{head}.{target}.{{kind}}",
        )
        for head in ("iou_prediction_head", "pred_obj_score_head", "output_hypernetworks_mlps.{mask}")
        for source, target in (("0", "proj_in"), ("1", "layers.0"), ("2", "proj_out"))
    ),
)
"""Mask decoder of promptable segmentation."""

TENSOR_RULES: tuple[TensorRule, ...] = (
    *VISION_RULES,
    *NECK_RULES,
    *TEXT_RULES,
    *FUSION_LAYER_RULES,
    *GEOMETRY_RULES,
    *DECODER_RULES,
    *SCORING_RULES,
    *MASK_RULES,
    *INTERACTIVE_PROMPT_RULES,
    *INTERACTIVE_DECODER_RULES,
)
"""Every tensor concept and promptable segmentation compute with."""

UNUSED_TENSORS: tuple[str, ...] = (
    # Rotary position table, which transformers computes from the configuration.
    "detector.backbone.vision_backbone.trunk.blocks.*.attn.freqs_cis",
    # Point prompts of concepts, which neither transformers nor this package has.
    "detector.geometry_encoder.points_*",
)
"""Tensors no model computes with, by name patterns whose ``*`` stands for any text."""

TRACKER_TENSORS: tuple[str, ...] = (
    # Mask prompts and object pointers of tracked objects.
    "tracker.model.interactive_mask_downsample.*",
    "tracker.model.interactive_obj_ptr_proj.*",
    # Tracker of up to 16 objects at once: its feature pyramid, memory, memory attention and mask decoder.
    "detector.backbone.vision_backbone.propagation_convs.*",
    "tracker.model.image_pe_layer.*",
    "tracker.model.maskmem_*",
    "tracker.model.no_obj_embed_spatial",
    "tracker.model.no_obj_ptr_linear.*",
    "tracker.model.obj_ptr_proj.*",
    "tracker.model.obj_ptr_tpos_proj.*",
    "tracker.model.output_invalid_embed",
    "tracker.model.output_valid_embed",
    "tracker.model.sam_mask_decoder.*",
    "tracker.model.transformer.encoder.*",
)
"""Tensors only the video tracker computes with, by the same patterns."""
