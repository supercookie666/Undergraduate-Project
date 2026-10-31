# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingDINO and GroundingCLIP detectors with MoE FFN.

This module provides MoE-enabled variants of GroundingDINO and GroundingCLIP
(GroundingDINOIndependent) that replace the standard FFN in decoder layers
with Sigmoid Gating Mixture of Experts (SigmoidMoEFFN).

Key Features:
- Drop-in replacement for standard detectors
- Uses GroundingDinoTransformerDecoder_MoE with MoE FFN layers
- Collects and averages auxiliary losses (sparsity + balance) from all layers
- Works with SetEpochInfoHook_MoE for warmup scheduling
"""
from typing import Dict

import torch

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList
from ..layers.transformer import GroundingDinoTransformerDecoder_MoE
from .grounding_dino import GroundingDINO
from .grounding_dino_independent import GroundingDINOIndependent


def _collect_moe_losses(decoder, losses: Dict) -> Dict:
    """Collect MoE auxiliary losses from decoder layers.

    Iterates through all decoder layers and collects sparsity and balance
    losses from SigmoidMoEFFN modules, then averages them.

    Args:
        decoder: The decoder module containing MoE layers.
        losses: Dictionary of existing losses to update.

    Returns:
        Dict: Updated losses dictionary with 'loss_moe_sparsity' and
            'loss_moe_balance' if MoE layers are present.
    """
    total_sparsity = 0.0
    total_balance = 0.0
    moe_layer_count = 0

    for layer in decoder.layers:
        if hasattr(layer, 'ffn') and hasattr(layer.ffn, 'get_auxiliary_loss'):
            aux_losses = layer.ffn.get_auxiliary_loss()
            if 'loss_moe_sparsity' in aux_losses:
                total_sparsity = total_sparsity + aux_losses['loss_moe_sparsity']
                total_balance = total_balance + aux_losses['loss_moe_balance']
                moe_layer_count += 1

    if moe_layer_count > 0:
        losses['loss_moe_sparsity'] = total_sparsity / moe_layer_count
        losses['loss_moe_balance'] = total_balance / moe_layer_count

    return losses


@MODELS.register_module()
class GroundingDINO_MoE(GroundingDINO):
    """GroundingDINO with Sigmoid Gating MoE FFN in decoder.

    This detector extends GroundingDINO by replacing the standard FFN
    in decoder layers with SigmoidMoEFFN for improved polysemy handling
    and sparse computation.

    The decoder config should include ffn_cfg with type='SigmoidMoEFFN'
    in layer_cfg to enable MoE layers.

    Example config:
        model = dict(
            type='GroundingDINO_MoE',
            decoder=dict(
                num_layers=6,
                layer_cfg=dict(
                    ffn_cfg=dict(
                        type='SigmoidMoEFFN',
                        embed_dims=256,
                        feedforward_channels=2048,
                        num_experts=4,
                    )
                )
            )
        )
    """

    def _init_layers(self) -> None:
        """Initialize layers with MoE decoder."""
        # Call parent's _init_layers but skip decoder initialization
        # We need to manually handle decoder with MoE version

        from ..layers import SinePositionalEncoding
        from ..layers.transformer.grounding_dino_layers import (
            GroundingDinoTransformerEncoder)
        import torch.nn as nn

        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)
        self.encoder = GroundingDinoTransformerEncoder(**self.encoder)

        # Use MoE decoder instead of standard decoder
        self.decoder = GroundingDinoTransformerDecoder_MoE(**self.decoder)

        self.embed_dims = self.encoder.embed_dims
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        num_feats = self.positional_encoding.num_feats
        assert num_feats * 2 == self.embed_dims, \
            f'embed_dims should be exactly 2 times of num_feats. ' \
            f'Found {self.embed_dims} and {num_feats}.'

        self.level_embed = nn.Parameter(
            torch.Tensor(self.num_feature_levels, self.embed_dims))
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)

        # text modules
        self.language_model = MODELS.build(self.language_model_cfg)
        self.text_feat_map = nn.Linear(
            self.language_model.language_backbone.body.language_dim,
            self.embed_dims,
            bias=True)

    def loss(self, batch_inputs, batch_data_samples) -> Dict:
        """Calculate losses including MoE auxiliary losses.

        Args:
            batch_inputs: Input images.
            batch_data_samples: Batch data samples.

        Returns:
            Dict: Loss dictionary with detection losses and MoE losses.
        """
        # Get standard detection losses
        losses = super().loss(batch_inputs, batch_data_samples)

        # Collect MoE auxiliary losses
        losses = _collect_moe_losses(self.decoder, losses)

        return losses


@MODELS.register_module()
class GroundingDINOIndependent_MoE(GroundingDINOIndependent):
    """GroundingCLIP with Sigmoid Gating MoE FFN in decoder.

    This detector extends GroundingDINOIndependent (GroundingCLIP) by
    replacing the standard FFN in decoder layers with SigmoidMoEFFN.

    GroundingCLIP uses sentence-level CLIP processing where each class
    is processed independently, making it efficient for large vocabularies.
    The MoE enhancement improves polysemy handling for similar class names.

    Example config:
        model = dict(
            type='GroundingDINOIndependent_MoE',
            language_model=dict(
                type='CLIPTextModelIndependent',
                name='openai/clip-vit-large-patch14',
            ),
            decoder=dict(
                num_layers=6,
                layer_cfg=dict(
                    ffn_cfg=dict(
                        type='SigmoidMoEFFN',
                        embed_dims=256,
                        feedforward_channels=2048,
                        num_experts=4,
                    )
                )
            )
        )
    """

    def _init_layers(self) -> None:
        """Initialize layers with MoE decoder."""
        # Same as GroundingDINO_MoE - replace decoder with MoE version

        from ..layers import SinePositionalEncoding
        from ..layers.transformer.grounding_dino_layers import (
            GroundingDinoTransformerEncoder)
        import torch.nn as nn

        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)
        self.encoder = GroundingDinoTransformerEncoder(**self.encoder)

        # Use MoE decoder instead of standard decoder
        self.decoder = GroundingDinoTransformerDecoder_MoE(**self.decoder)

        self.embed_dims = self.encoder.embed_dims
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        num_feats = self.positional_encoding.num_feats
        assert num_feats * 2 == self.embed_dims, \
            f'embed_dims should be exactly 2 times of num_feats. ' \
            f'Found {self.embed_dims} and {num_feats}.'

        self.level_embed = nn.Parameter(
            torch.Tensor(self.num_feature_levels, self.embed_dims))
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)

        # text modules
        self.language_model = MODELS.build(self.language_model_cfg)
        self.text_feat_map = nn.Linear(
            self.language_model.language_backbone.body.language_dim,
            self.embed_dims,
            bias=True)

    def loss(self, batch_inputs, batch_data_samples) -> Dict:
        """Calculate losses including MoE auxiliary losses.

        Args:
            batch_inputs: Input images.
            batch_data_samples: Batch data samples.

        Returns:
            Dict: Loss dictionary with detection losses and MoE losses.
        """
        # Get standard detection losses
        losses = super().loss(batch_inputs, batch_data_samples)

        # Collect MoE auxiliary losses
        losses = _collect_moe_losses(self.decoder, losses)

        return losses
