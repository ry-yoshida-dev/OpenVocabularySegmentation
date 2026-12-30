"""
Names of the tracker's tensors in Meta's SAM 3.1 checkpoint, and of the same weights in ``MultiplexTrackerModel``.
"""

from ...multiplex_checkpoint import TensorRule

NECK_RULES: tuple[TensorRule, ...] = tuple(
    TensorRule.renamed(
        f"detector.backbone.vision_backbone.propagation_convs.{{level}}.{source}.{{kind}}",
        f"propagation.neck.fpn_layers.{{level}}.{target}.{{kind}}",
    )
    for source, target in (
        ("dconv_2x2", "scale_layers.0"),
        ("dconv_2x2_0", "scale_layers.0"),
        ("dconv_2x2_1", "scale_layers.2"),
        ("conv_1x1", "proj1"),
        ("conv_3x3", "proj2"),
    )
)
"""Feature pyramid of the tracked frames."""

PROMPT_RULES: tuple[TensorRule, ...] = (
    TensorRule.renamed("tracker.model.interactive_mask_downsample.{kind}", "prompting.mask_downsampling.{kind}"),
)
"""Mask prompts."""

POINTER_RULES: tuple[TensorRule, ...] = (
    *(
        TensorRule.renamed(
            f"tracker.model.{source}.layers.{source_layer}.{{kind}}", f"pointers.{target}.{target_layer}.{{kind}}"
        )
        for source, target in (("obj_ptr_proj", "propagated"), ("interactive_obj_ptr_proj", "prompted"))
        for source_layer, target_layer in (("0", "proj_in"), ("1", "layers.0"), ("2", "proj_out"))
    ),
    TensorRule.renamed("tracker.model.no_obj_ptr_linear.{kind}", "pointers.absent.{kind}"),
)
"""Object pointers."""

MEMORY_ATTENTION_RULES: tuple[TensorRule, ...] = (
    TensorRule.renamed("tracker.model.maskmem_tpos_enc", "propagation.memory_attention.age_codes"),
    TensorRule.renamed(
        "tracker.model.obj_ptr_tpos_proj.{kind}", "propagation.memory_attention.pointer_age_projection.{kind}"
    ),
    TensorRule.renamed("tracker.model.transformer.encoder.norm.{kind}", "propagation.memory_attention.norm.{kind}"),
    *(
        TensorRule.renamed(
            f"tracker.model.transformer.encoder.layers.{{layer}}.{source}.{{kind}}",
            f"propagation.memory_attention.layers.{{layer}}.{target}.{{kind}}",
        )
        for source, target in (
            ("self_attn_q_proj", "self_query"),
            ("self_attn_k_proj", "self_key"),
            ("self_attn_v_proj", "self_value"),
            ("self_attn_out_proj", "self_output"),
            ("cross_attn_q_proj", "memory_query"),
            ("cross_attn_k_proj", "memory_key"),
            ("cross_attn_v_proj", "memory_value"),
            ("cross_attn_out_proj", "memory_output"),
            ("image_cross_attn_q_proj", "image_query"),
            ("image_cross_attn_k_proj", "image_key"),
            ("linear1", "feed_forward_in"),
            ("linear2", "feed_forward_out"),
            ("norm1", "self_norm"),
            ("norm2", "memory_norm"),
            ("norm3", "feed_forward_norm"),
        )
    ),
)
"""Attention to the memory."""

MEMORY_ENCODER_RULES: tuple[TensorRule, ...] = (
    TensorRule.renamed(
        "tracker.model.maskmem_backbone.mask_downsampler.encoder.{index}.{kind}",
        "propagation.memory_encoder.mask_downsampling.{index}.{kind}",
    ),
    TensorRule.renamed(
        "tracker.model.maskmem_backbone.pix_feat_proj.{kind}", "propagation.memory_encoder.image_projection.{kind}"
    ),
    TensorRule.renamed(
        "tracker.model.maskmem_backbone.fuser.layers.{layer}.gamma",
        "propagation.memory_encoder.fuser.layers.{layer}.scale",
    ),
    *(
        TensorRule.renamed(
            f"tracker.model.maskmem_backbone.fuser.layers.{{layer}}.{source}.{{kind}}",
            f"propagation.memory_encoder.fuser.layers.{{layer}}.{target}.{{kind}}",
        )
        for source, target in (
            ("dwconv", "depthwise_conv"),
            ("norm", "layer_norm"),
            ("pwconv1", "pointwise_conv1"),
            ("pwconv2", "pointwise_conv2"),
        )
    ),
    TensorRule.renamed("tracker.model.no_obj_embed_spatial", "propagation.memory_encoder.absent_codes"),
)
"""Mask memory."""

MASK_DECODER_RULES: tuple[TensorRule, ...] = (
    TensorRule.renamed(
        "tracker.model.image_pe_layer.positional_encoding_gaussian_matrix",
        "propagation.position_table.positional_embedding",
    ),
    TensorRule.renamed("tracker.model.output_valid_embed", "propagation.mask_decoder.used_codes"),
    TensorRule.renamed("tracker.model.output_invalid_embed", "propagation.mask_decoder.unused_codes"),
    *(
        TensorRule.renamed(f"tracker.model.sam_mask_decoder.{source}", f"propagation.mask_decoder.{target}")
        for source, target in (
            ("obj_score_token.weight", "presence_tokens"),
            ("iou_token.weight", "iou_tokens"),
            ("mask_tokens.weight", "mask_tokens"),
            ("conv_s0.{kind}", "fine_projection.{kind}"),
            ("conv_s1.{kind}", "middle_projection.{kind}"),
            ("output_upscaling.0.{kind}", "middle_upscaling.{kind}"),
            ("output_upscaling.1.{kind}", "middle_norm.{kind}"),
            ("output_upscaling.3.{kind}", "fine_upscaling.{kind}"),
            ("transformer.norm_final_attn.{kind}", "transformer.layer_norm_final_attn.{kind}"),
            ("transformer.layers.{layer}.norm{norm}.{kind}", "transformer.layers.{layer}.layer_norm{norm}.{kind}"),
            ("transformer.layers.{layer}.mlp.lin1.{kind}", "transformer.layers.{layer}.mlp.proj_in.{kind}"),
            ("transformer.layers.{layer}.mlp.lin2.{kind}", "transformer.layers.{layer}.mlp.proj_out.{kind}"),
        )
    ),
    *(
        TensorRule.renamed(
            f"tracker.model.sam_mask_decoder.transformer.{attention}.{source}.{{kind}}",
            f"propagation.mask_decoder.transformer.{attention}.{target}.{{kind}}",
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
            f"tracker.model.sam_mask_decoder.{source}.layers.{source_layer}.{{kind}}",
            f"propagation.mask_decoder.{target}.{target_layer}.{{kind}}",
        )
        for source, target in (
            ("iou_prediction_head", "iou_head"),
            ("pred_obj_score_head", "presence_head"),
            ("output_hypernetworks_mlps.{candidate}", "mask_heads.{candidate}"),
        )
        for source_layer, target_layer in (("0", "proj_in"), ("1", "layers.0"), ("2", "proj_out"))
    ),
)
"""Mask decoder of tracked objects."""

TRACKER_RULES: tuple[TensorRule, ...] = (
    *NECK_RULES,
    *PROMPT_RULES,
    *POINTER_RULES,
    *MEMORY_ATTENTION_RULES,
    *MEMORY_ENCODER_RULES,
    *MASK_DECODER_RULES,
)
"""Every tensor the tracker computes with, besides those of promptable segmentation."""
