# Copyright (c) OpenMMLab. All rights reserved.
"""Dual-output decoder detector based on NoTextSelfAttention variant."""

from typing import Dict, Optional

from torch import Tensor

from mmdet.registry import MODELS
from ..layers import SinePositionalEncoding
from ..layers.transformer import (
    GroundingDinoTransformerDecoderStdDualOutput,
    GroundingDinoTransformerEncoder_NoTextSelfAttention)
from .grounding_dino_independent_no_text_self_attention import \
    GroundingDINOIndependentNoTextSelfAttention

import torch.nn as nn


@MODELS.register_module()
class GroundingDINOIndependentNoTextSADualOutput(
        GroundingDINOIndependentNoTextSelfAttention):
    """NoTextSelfAttention detector with dual-output decoder."""

    def _init_layers(self) -> None:
        """Replace decoder with std dual-output variant."""
        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)
        self.encoder = GroundingDinoTransformerEncoder_NoTextSelfAttention(
            **self.encoder)
        # Dual-output decoder instead of standard decoder
        self.decoder = GroundingDinoTransformerDecoderStdDualOutput(
            **self.decoder)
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

    def forward_decoder(self,
                        query: Tensor,
                        memory: Tensor,
                        memory_mask: Tensor,
                        reference_points: Tensor,
                        spatial_shapes: Tensor,
                        level_start_index: Tensor,
                        valid_ratios: Tensor,
                        dn_mask: Optional[Tensor] = None,
                        **kwargs) -> Dict:
        """Forward decoder returning both cls and loc hidden states."""
        inter_states_cls, inter_states_loc, references = self.decoder(
            query=query,
            value=memory,
            key_padding_mask=memory_mask,
            self_attn_mask=dn_mask,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            reg_branches=self.bbox_head.reg_branches,
            **kwargs)

        # Gradient hack for distributed training when no denoising queries
        if len(query) == self.num_queries:
            hack = self.dn_query_generator.label_embedding.weight[0, 0] * 0.0
            inter_states_cls[0] += hack
            inter_states_loc[0] += hack

        decoder_outputs_dict = dict(
            hidden_states_cls=inter_states_cls,
            hidden_states=inter_states_loc,
            references=list(references))
        return decoder_outputs_dict
