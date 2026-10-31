# Copyright (c) OpenMMLab. All rights reserved.
"""
Monkey patch for GroundingDINO layers to fix PyTorch 2.x attention mask compatibility.

This patch fixes the RuntimeError: "The shape of the 3D attn_mask is torch.Size([4, 2, 77]),
but should be (8, 77, 77)" that occurs with PyTorch 2.x + transformers 4.36+.

The issue is in grounding_dino_layers.py line 242-243 where the mask shape is incorrect
for PyTorch 2.x MultiheadAttention.

Usage:
    Import this module before training to apply the fix:

    from mmdet.models.layers.transformer.grounding_dino_layers_fix import apply_grounding_dino_fix
    apply_grounding_dino_fix()
"""

import torch
from torch import Tensor


def patched_grounding_dino_encoder_forward(
    self,
    query: Tensor,
    query_pos: Tensor,
    key_padding_mask: Tensor,
    spatial_shapes: Tensor,
    level_start_index: Tensor,
    valid_ratios: Tensor,
    memory_text: Tensor = None,
    text_attention_mask: Tensor = None,
    pos_text: Tensor = None,
    text_self_attention_masks: Tensor = None,
    position_ids: Tensor = None):
    """Patched forward function that fixes attention mask handling."""
    from .utils import get_text_sine_pos_embed

    output = query
    reference_points = self.get_encoder_reference_points(
        spatial_shapes, valid_ratios, device=query.device)

    if self.text_layers:
        # generate pos_text
        bs, n_text, _ = memory_text.shape
        if pos_text is None and position_ids is None:
            pos_text = (
                torch.arange(n_text,
                             device=memory_text.device).float().unsqueeze(
                                 0).unsqueeze(-1).repeat(bs, 1, 1))
            pos_text = get_text_sine_pos_embed(
                pos_text, num_pos_feats=self.embed_dims, exchange_xy=False)
        if position_ids is not None:
            pos_text = get_text_sine_pos_embed(
                position_ids[..., None],
                num_pos_feats=self.embed_dims,
                exchange_xy=False)

    # main process
    for layer_id, layer in enumerate(self.layers):
        if self.fusion_layers:
            output, memory_text = self.fusion_layers[layer_id](
                visual_feature=output,
                lang_feature=memory_text,
                attention_mask_v=key_padding_mask,
                attention_mask_l=text_attention_mask,
            )
        if self.text_layers:
            text_num_heads = self.text_layers[
                layer_id].self_attn_cfg.num_heads

            # FIX: Properly handle text_self_attention_masks which should be [B, C, C]
            # For sentence-level processing, we now have proper 3D mask from grounding_dino_independent.py
            #
            # PyTorch 2.x MultiheadAttention expects:
            #   - attn_mask: [L, L] or [B*num_heads, L, L]
            #   - key_padding_mask: [B, L]
            #
            # For sentence-level, all tokens are valid, so we can either:
            # 1. Pass None for both masks (all tokens attend to all)
            # 2. Properly format the 3D mask
            
            # Check if text_self_attention_masks is 3D [B, C, C] or 2D [B, C]
            if text_self_attention_masks is not None and text_self_attention_masks.dim() == 3:
                # Proper 3D mask: expand to [B*num_heads, C, C]
                B, C, _ = text_self_attention_masks.shape
                attn_mask = (~text_self_attention_masks).unsqueeze(1).expand(
                    B, text_num_heads, C, C).reshape(B * text_num_heads, C, C)
                key_pad_mask = None
            elif text_self_attention_masks is not None and text_self_attention_masks.dim() == 2:
                # Legacy 2D mask [B, C]: use as key_padding_mask
                attn_mask = None
                key_pad_mask = ~text_self_attention_masks.bool()
            else:
                # No mask: all attend to all
                attn_mask = None
                key_pad_mask = None
            
            memory_text = self.text_layers[layer_id](
                query=memory_text,
                query_pos=(pos_text if pos_text is not None else None),
                attn_mask=attn_mask,
                key_padding_mask=key_pad_mask,
            )
        output = layer(
            query=output,
            query_pos=query_pos,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            key_padding_mask=key_padding_mask)

    return output, memory_text


def apply_grounding_dino_fix():
    """Apply the monkey patch to fix GroundingDINO encoder."""
    try:
        from mmdet.models.layers.transformer.grounding_dino_layers import GroundingDinoTransformerEncoder

        # Save original forward method for reference
        if not hasattr(GroundingDinoTransformerEncoder, '_original_forward'):
            GroundingDinoTransformerEncoder._original_forward = GroundingDinoTransformerEncoder.forward

        # Apply the patched forward method
        GroundingDinoTransformerEncoder.forward = patched_grounding_dino_encoder_forward

        print("✓ GroundingDINO encoder patch applied successfully!")
        print("  Fixed: Attention mask shape issue for PyTorch 2.x compatibility")

    except ImportError as e:
        print(f"✗ Failed to apply GroundingDINO patch: {e}")
        print("  Make sure you're in the MMDetection environment")


def remove_grounding_dino_fix():
    """Remove the monkey patch and restore original behavior."""
    try:
        from mmdet.models.layers.transformer.grounding_dino_layers import GroundingDinoTransformerEncoder

        if hasattr(GroundingDinoTransformerEncoder, '_original_forward'):
            GroundingDinoTransformerEncoder.forward = GroundingDinoTransformerEncoder._original_forward
            delattr(GroundingDinoTransformerEncoder, '_original_forward')
            print("✓ GroundingDINO encoder patch removed")
        else:
            print("  No patch to remove")

    except ImportError as e:
        print(f"✗ Failed to remove patch: {e}")


# Auto-apply patch when this module is imported
# This allows using custom_imports in config to automatically fix CLIP compatibility
import sys
if '_grounding_dino_fix_applied' not in sys.modules:
    apply_grounding_dino_fix()
    sys.modules['_grounding_dino_fix_applied'] = True


if __name__ == '__main__':
    # Test the patch
    print("Testing GroundingDINO encoder patch...")
    apply_grounding_dino_fix()
