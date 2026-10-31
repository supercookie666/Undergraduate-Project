# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingCLIP no-text-SA detector with a SwiGLU text adapter."""

import torch.nn as nn

from mmdet.registry import MODELS
from ..layers import ResidualSwiGLUTextMap
from .dino import DINO
from .grounding_dino_independent_no_text_self_attention import (
    GroundingDINOIndependentNoTextSelfAttention)


@MODELS.register_module()
class GroundingDINOIndependentNoTextSelfAttentionSwiGLUTextAdapter(
        GroundingDINOIndependentNoTextSelfAttention):
    """No-text-self-attention GroundingCLIP with residual SwiGLU text map."""

    def __init__(self,
                 *args,
                 swiglu_expansion: int = 4,
                 **kwargs) -> None:
        self.swiglu_expansion = swiglu_expansion
        super().__init__(*args, **kwargs)
        if isinstance(self.text_feat_map, nn.Identity):
            self._replace_text_feat_map()

    def _init_layers(self) -> None:
        """Initialize layers and replace the text feature map only here."""
        super()._init_layers()
        self._replace_text_feat_map()

    def _replace_text_feat_map(self) -> None:
        """Install the residual SwiGLU text projection adapter."""
        language_dim = self.language_model.language_backbone.body.language_dim
        self.text_feat_map = ResidualSwiGLUTextMap(
            input_dim=language_dim,
            output_dim=self.embed_dims,
            expansion=self.swiglu_expansion)

    def init_weights(self) -> None:
        """Initialize detector weights while preserving adapter init."""
        DINO.init_weights(self)
