# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingDINO detector without vision-language fusion in encoder.

This module provides a modified version of GroundingDINO for ablation study,
where the vision-language cross-modal attention (fusion layers) in the encoder
can be disabled to evaluate its impact on model performance.
"""

import torch
import torch.nn as nn

from mmdet.registry import MODELS
from .grounding_dino import GroundingDINO
from ..layers import SinePositionalEncoding, GroundingDinoTransformerEncoder_NoFusion
from ..layers.transformer import GroundingDinoTransformerDecoder


@MODELS.register_module()
class GroundingDINO_NoFusion(GroundingDINO):
    """GroundingDINO detector with optional vision-language fusion.

    This is a modified version of GroundingDINO for ablation studies.
    It uses GroundingDinoTransformerEncoder_NoFusion which can optionally
    disable the vision-language cross-modal attention in the encoder.

    Key Difference from Original GroundingDINO:
    - Uses GroundingDinoTransformerEncoder_NoFusion instead of
      GroundingDinoTransformerEncoder
    - Supports `use_fusion` parameter in encoder config to enable/disable
      vision-language fusion layers

    Args:
        Same as GroundingDINO, with additional encoder parameter:
        - encoder.use_fusion (bool): Whether to use vision-language fusion.
          If False, vision and language features are processed independently
          without cross-modal attention in the encoder. Defaults to False.

    Example Config:
        >>> model = dict(
        >>>     type='GroundingDINO_NoFusion',
        >>>     encoder=dict(
        >>>         use_fusion=False,  # Disable fusion for ablation study
        >>>         # ... other encoder configs
        >>>     ),
        >>>     # ... other configs same as GroundingDINO
        >>> )
    """

    def _init_layers(self) -> None:
        """Initialize layers using NoFusion encoder.

        This method overrides the parent class method to use
        GroundingDinoTransformerEncoder_NoFusion instead of the original
        GroundingDinoTransformerEncoder.
        """
        # Positional encoding - same as original
        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)

        # Use NoFusion encoder - this is the key modification
        self.encoder = GroundingDinoTransformerEncoder_NoFusion(**self.encoder)

        # Decoder - same as original
        self.decoder = GroundingDinoTransformerDecoder(**self.decoder)

        # Embedding dimension - same as original
        self.embed_dims = self.encoder.embed_dims

        # Query embedding - same as original
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)

        # Verify positional encoding dimensions - same as original
        num_feats = self.positional_encoding.num_feats
        assert num_feats * 2 == self.embed_dims, \
            f'embed_dims should be exactly 2 times of num_feats. ' \
            f'Found {self.embed_dims} and {num_feats}.'

        # Level embedding - same as original
        self.level_embed = nn.Parameter(
            torch.Tensor(self.num_feature_levels, self.embed_dims))

        # Memory transformation layers - same as original
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)

        # Text modules - same as original
        self.language_model = MODELS.build(self.language_model_cfg)
        self.text_feat_map = nn.Linear(
            self.language_model.language_backbone.body.language_dim,
            self.embed_dims,
            bias=True)

        # Print fusion status for debugging
        use_fusion = self.encoder.use_fusion
        fusion_status = "ENABLED" if use_fusion else "DISABLED"
        print(f"\n{'='*70}")
        print(f"[INFO] GroundingDINO_NoFusion initialized")
        print(f"[INFO] Vision-Language Fusion: {fusion_status}")
        if not use_fusion:
            print(f"[INFO] Running ablation study WITHOUT encoder fusion layers")
        print(f"{'='*70}\n")

    # All other methods are inherited from GroundingDINO
    # including:
    # - init_weights()
    # - forward_train()
    # - forward_test()
    # - extract_feat()
    # - etc.
