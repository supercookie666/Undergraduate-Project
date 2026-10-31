# Copyright (c) OpenMMLab. All rights reserved.
"""MoE-enhanced GroundingDINO Transformer Decoder Layers.

This module provides MoE (Mixture of Experts) versions of the GroundingDINO
Transformer decoder layers that support dynamic FFN type selection via config.
"""
import torch.nn as nn
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import FFN, MultiheadAttention
from mmcv.ops import MultiScaleDeformableAttention
from mmengine.model import ModuleList

from mmdet.registry import MODELS
from .dino_layers import DinoTransformerDecoder
from .grounding_dino_layers import GroundingDinoTransformerDecoderLayer
from .utils import MLP


@MODELS.register_module()
class GroundingDinoTransformerDecoderLayer_MoE(
        GroundingDinoTransformerDecoderLayer):
    """GroundingDINO Decoder Layer with dynamic FFN type support.

    This layer extends GroundingDinoTransformerDecoderLayer to support
    registry-based FFN building, allowing SigmoidMoEFFN or other custom
    FFN types to be specified via config.

    The layer is identical to the parent class except that:
    - If ffn_cfg contains a 'type' key, MODELS.build() is used
    - Otherwise, standard FFN is used (backward compatible)

    Args:
        cross_attn_text_cfg (dict): Config for text cross-attention.
        **kwargs: Additional arguments passed to parent class.

    Example:
        >>> layer_cfg = dict(
        ...     self_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
        ...     cross_attn_text_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
        ...     cross_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
        ...     ffn_cfg=dict(
        ...         type='SigmoidMoEFFN',
        ...         embed_dims=256,
        ...         feedforward_channels=2048,
        ...         num_experts=4))
        >>> layer = GroundingDinoTransformerDecoderLayer_MoE(**layer_cfg)
    """

    def _init_layers(self) -> None:
        """Initialize self_attn, cross-attn, ffn, and norms.

        Overrides parent to support registry-based FFN building.
        """
        self.self_attn = MultiheadAttention(**self.self_attn_cfg)
        self.cross_attn_text = MultiheadAttention(**self.cross_attn_text_cfg)
        self.cross_attn = MultiScaleDeformableAttention(**self.cross_attn_cfg)
        self.embed_dims = self.self_attn.embed_dims

        # Support dynamic FFN type via registry
        if self.ffn_cfg.get('type') is not None:
            self.ffn = MODELS.build(self.ffn_cfg)
        else:
            self.ffn = FFN(**self.ffn_cfg)

        norms_list = [
            build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(4)
        ]
        self.norms = ModuleList(norms_list)


@MODELS.register_module()
class GroundingDinoTransformerDecoder_MoE(DinoTransformerDecoder):
    """GroundingDINO Decoder with MoE-enabled decoder layers.

    This decoder uses GroundingDinoTransformerDecoderLayer_MoE instead of
    the standard GroundingDinoTransformerDecoderLayer, enabling MoE FFN
    support via config.

    Args:
        num_layers (int): Number of decoder layers.
        layer_cfg (dict): Config for decoder layers. Should include ffn_cfg
            with optional 'type' field for MoE FFN.
        post_norm_cfg (dict, optional): Config for post normalization.
            Should be None for GroundingDINO.
        return_intermediate (bool): Whether to return intermediate outputs.

    Example:
        >>> decoder_cfg = dict(
        ...     num_layers=6,
        ...     layer_cfg=dict(
        ...         ffn_cfg=dict(
        ...             type='SigmoidMoEFFN',
        ...             embed_dims=256,
        ...             feedforward_channels=2048,
        ...             num_experts=4)),
        ...     post_norm_cfg=None,
        ...     return_intermediate=True)
        >>> decoder = GroundingDinoTransformerDecoder_MoE(**decoder_cfg)
    """

    def _init_layers(self) -> None:
        """Initialize decoder layers with MoE support."""
        self.layers = ModuleList([
            GroundingDinoTransformerDecoderLayer_MoE(**self.layer_cfg)
            for _ in range(self.num_layers)
        ])
        self.embed_dims = self.layers[0].embed_dims
        if self.post_norm_cfg is not None:
            raise ValueError('There is not post_norm in '
                             f'{self._get_name()}')
        self.ref_point_head = MLP(self.embed_dims * 2, self.embed_dims,
                                  self.embed_dims, 2)
        self.norm = nn.LayerNorm(self.embed_dims)
