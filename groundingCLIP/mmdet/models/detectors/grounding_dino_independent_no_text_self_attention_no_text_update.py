# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingCLIP detector without text self-attention or text updates."""

from typing import Dict

import torch.nn as nn
from torch import Tensor

from mmdet.registry import MODELS
from ..layers import (
    GroundingDinoTransformerEncoder_NoTextSelfAttentionNoTextUpdate,
    SinePositionalEncoding)
from ..layers.transformer import GroundingDinoTransformerDecoder
from .grounding_dino_independent import GroundingDINOIndependent


@MODELS.register_module()
class GroundingDINOIndependentNoTextSelfAttentionNoTextUpdate(
        GroundingDINOIndependent):
    """GroundingDINOIndependent variant with text-preserving encoder fusion."""

    def _init_layers(self) -> None:
        """Initialize layers using the no-text-update encoder."""
        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)
        self.encoder = \
            GroundingDinoTransformerEncoder_NoTextSelfAttentionNoTextUpdate(
                **self.encoder)
        self.decoder = GroundingDinoTransformerDecoder(**self.decoder)
        self.embed_dims = self.encoder.embed_dims
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        num_feats = self.positional_encoding.num_feats
        assert num_feats * 2 == self.embed_dims, (
            'embed_dims should be exactly 2 times of num_feats. '
            f'Found {self.embed_dims} and {num_feats}.')

        self.level_embed = nn.Parameter(
            Tensor(self.num_feature_levels, self.embed_dims))
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)

        self.language_model = MODELS.build(self.language_model_cfg)
        self.text_feat_map = nn.Linear(
            self.language_model.language_backbone.body.language_dim,
            self.embed_dims,
            bias=True)

    def forward_encoder(self, feat: Tensor, feat_mask: Tensor,
                        feat_pos: Tensor, spatial_shapes: Tensor,
                        level_start_index: Tensor, valid_ratios: Tensor,
                        text_dict: Dict) -> Dict:
        """Forward encoder while keeping ``memory_text`` unchanged."""
        memory_text_input = text_dict['embedded']
        text_token_mask = text_dict.get('masks')

        batch_size = feat.size(0)
        if memory_text_input.dim() == 2:
            num_classes, embed_dims = memory_text_input.shape
            memory_text_input = memory_text_input.unsqueeze(0).expand(
                batch_size, num_classes, embed_dims)

        if text_token_mask is not None and text_token_mask.dim() == 1:
            text_token_mask = text_token_mask.unsqueeze(0).expand(
                batch_size, -1)

        memory, memory_text = self.encoder(
            query=feat,
            query_pos=feat_pos,
            key_padding_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            memory_text=memory_text_input,
            text_attention_mask=~text_token_mask
            if text_token_mask is not None else None)

        return dict(
            memory=memory,
            memory_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            memory_text=memory_text,
            text_token_mask=text_token_mask)
