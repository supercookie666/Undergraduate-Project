# Copyright (c) OpenMMLab. All rights reserved.
"""Dual-output decoder detector separating cls and loc hidden states."""

from typing import Dict, Optional

from torch import Tensor

from mmdet.registry import MODELS
from ..layers import SinePositionalEncoding
from ..layers.transformer import (GroundingDinoTransformerDecoderDualOutput,
                                  GroundingDinoTransformerEncoderV3Simple)
from ..dense_heads.sentence_level_contrastive import (
    SentenceLevelContrastiveEmbed)
from .grounding_dino_independent_v3_simple import (
    GroundingDINOIndependentV3Simple)

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@MODELS.register_module()
class GroundingDINOIndependentV3SimpleDualOutput(
        GroundingDINOIndependentV3Simple):
    """V3Simple detector with dual-output decoder for separated cls/loc."""

    def _init_layers(self) -> None:
        """Replace decoder with dual-output variant."""
        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)
        self.encoder = GroundingDinoTransformerEncoderV3Simple(
            clip_dim=self.clip_dim,
            use_text_to_image_fusion=self.use_raw_clip_encoder_fusion,
            raw_clip_fusion_mode=self.encoder_raw_clip_fusion_mode,
            cross_attn_text_cfg=self.encoder_raw_clip_fusion_cfg,
            **self.encoder)
        # Dual-output decoder instead of V3Simple decoder
        self.decoder = GroundingDinoTransformerDecoderDualOutput(
            clip_dim=self.clip_dim, **self.decoder)
        self.embed_dims = self.encoder.embed_dims
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        num_feats = self.positional_encoding.num_feats
        assert num_feats * 2 == self.embed_dims, (
            "embed_dims should be exactly 2 times of num_feats. "
            f"Found {self.embed_dims} and {num_feats}.")

        self.level_embed = nn.Parameter(
            Tensor(self.num_feature_levels, self.embed_dims))
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)

        self.language_model = MODELS.build(self.language_model_cfg)
        self.text_feat_map = nn.Linear(
            self.language_model.language_backbone.body.language_dim,
            self.embed_dims,
            bias=True)
        self.visual_proj_cls = nn.Linear(
            self.embed_dims, self.clip_dim, bias=False)
        self.logit_scale_enc = nn.Parameter(
            torch.tensor(math.log(1 / 0.07), dtype=torch.float32))
        self.encoder_cls_embed = SentenceLevelContrastiveEmbed(
            log_scale="auto", bias=True)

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
