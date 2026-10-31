# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingDINO decoder ablation without query self-attention."""

import torch.nn as nn
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import FFN, MultiheadAttention
from mmcv.ops import MultiScaleDeformableAttention
from mmengine.model import ModuleList
from torch import Tensor

from mmdet.utils import OptConfigType
from .deformable_detr_layers import DeformableDetrTransformerDecoderLayer
from .dino_layers import DinoTransformerDecoder
from .utils import MLP


class GroundingDinoTransformerDecoderLayer_NoSelfAttn(
        DeformableDetrTransformerDecoderLayer):
    """GroundingDINO decoder layer without query self-attention."""

    def __init__(self,
                 cross_attn_text_cfg: OptConfigType = dict(
                     embed_dims=256,
                     num_heads=8,
                     dropout=0.0,
                     batch_first=True),
                 **kwargs) -> None:
        self.cross_attn_text_cfg = cross_attn_text_cfg
        if "batch_first" not in self.cross_attn_text_cfg:
            self.cross_attn_text_cfg["batch_first"] = True
        super().__init__(**kwargs)

    def _init_layers(self) -> None:
        """Initialize cross-attn, ffn, and norms."""
        self.cross_attn_text = MultiheadAttention(**self.cross_attn_text_cfg)
        self.cross_attn = MultiScaleDeformableAttention(**self.cross_attn_cfg)
        self.embed_dims = self.cross_attn_text.embed_dims
        self.ffn = FFN(**self.ffn_cfg)
        norms_list = [
            build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(3)
        ]
        self.norms = ModuleList(norms_list)

    def forward(self,
                query: Tensor,
                key: Tensor = None,
                value: Tensor = None,
                query_pos: Tensor = None,
                key_pos: Tensor = None,
                self_attn_mask: Tensor = None,
                cross_attn_mask: Tensor = None,
                key_padding_mask: Tensor = None,
                memory_text: Tensor = None,
                text_attention_mask: Tensor = None,
                **kwargs) -> Tensor:
        """Implements decoder layer without query self-attention.

        `self_attn_mask` is accepted for API compatibility with DINO decoder
        layers, but it is intentionally unused because the query self-attention
        path is removed in this ablation.
        """
        del self_attn_mask

        query = self.cross_attn_text(
            query=query,
            query_pos=query_pos,
            key=memory_text,
            value=memory_text,
            key_padding_mask=text_attention_mask)
        query = self.norms[0](query)

        query = self.cross_attn(
            query=query,
            key=key,
            value=value,
            query_pos=query_pos,
            key_pos=key_pos,
            attn_mask=cross_attn_mask,
            key_padding_mask=key_padding_mask,
            **kwargs)
        query = self.norms[1](query)

        query = self.ffn(query)
        query = self.norms[2](query)
        return query


class GroundingDinoTransformerDecoder_NoSelfAttn(DinoTransformerDecoder):
    """GroundingDINO decoder that swaps in no-self-attention layers."""

    def _init_layers(self) -> None:
        self.layers = ModuleList([
            GroundingDinoTransformerDecoderLayer_NoSelfAttn(**self.layer_cfg)
            for _ in range(self.num_layers)
        ])
        self.embed_dims = self.layers[0].embed_dims
        if self.post_norm_cfg is not None:
            raise ValueError(
                f"There is not post_norm in "
                f"{self.__class__.__name__}")
        self.ref_point_head = MLP(self.embed_dims * 2, self.embed_dims,
                                  self.embed_dims, 2)
        self.norm = nn.LayerNorm(self.embed_dims)
