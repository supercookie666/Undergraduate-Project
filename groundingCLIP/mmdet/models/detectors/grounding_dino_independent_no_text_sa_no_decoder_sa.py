# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingCLIP detector without text SA and decoder query SA."""

import torch.nn as nn
from torch import Tensor

from mmdet.registry import MODELS
from ..layers import (GroundingDinoTransformerEncoder_NoTextSelfAttention,
                      SinePositionalEncoding)
from ..layers.transformer import GroundingDinoTransformerDecoder_NoSelfAttn
from .grounding_dino_independent_no_text_self_attention import (
    GroundingDINOIndependentNoTextSelfAttention)


@MODELS.register_module()
class GroundingDINOIndependentNoTextSANoDecoderSA(
        GroundingDINOIndependentNoTextSelfAttention):
    """GroundingDINOIndependent without text SA and decoder query SA."""

    def _init_layers(self) -> None:
        """Initialize layers with the no-self-attention decoder ablation."""
        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)
        self.encoder = GroundingDinoTransformerEncoder_NoTextSelfAttention(
            **self.encoder)
        self.decoder = GroundingDinoTransformerDecoder_NoSelfAttn(
            **self.decoder)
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
