# Copyright (c) OpenMMLab. All rights reserved.
"""Sigmoid Gating Mixture of Experts FFN for GroundingDINO/GroundingCLIP Decoder.

This module implements a Sigmoid-gated MoE layer to replace the standard FFN
in Transformer Decoder layers. Key features:
- Sigmoid gating instead of Softmax (allows multiple experts to be activated)
- Straight-Through Estimator (STE) for gradient flow through hard gates
- Gate warmup for stable training from scratch
- Top-K inference for consistent latency
- Auxiliary losses for sparsity and load balancing
"""
import math

import torch
import torch.nn as nn
from mmcv.cnn.bricks.transformer import FFN
from mmengine.model import BaseModule

from mmdet.registry import MODELS


@MODELS.register_module()
class SigmoidMoEFFN(BaseModule):
    """Sigmoid-gated Mixture of Experts FFN for Transformer Decoder.

    This module replaces the standard FFN in Transformer Decoder with
    a sparse MoE layer using Sigmoid gating instead of Softmax.

    Key Features:
    - Straight-Through Estimator (STE) for gradient flow through hard gates
    - Gate warmup for stable training from scratch
    - Top-K fallback for consistent inference latency
    - Negative bias initialization to prevent OOM at start

    Args:
        embed_dims (int): Input/output feature dimension. Default: 256.
        feedforward_channels (int): Total hidden dimension, split among experts.
            Default: 2048.
        num_experts (int): Number of expert networks. Default: 4.
        threshold (float): Activation threshold for sigmoid gating. Default: 0.5.
        gate_warmup_epochs (int): Number of epochs to run in dense mode before
            enabling sparse gating. Default: 6.
        sparsity_loss_weight (float): Weight for sparsity auxiliary loss.
            Default: 0.01.
        balance_loss_weight (float): Weight for load balancing auxiliary loss.
            Default: 0.01.
        topk_inference (int): Max number of experts to activate during inference.
            Default: 2.
        ffn_drop (float): Dropout rate for FFN layers. Default: 0.0.
        init_cfg (dict, optional): Initialization config. Default: None.

    Example:
        >>> moe = SigmoidMoEFFN(embed_dims=256, feedforward_channels=2048)
        >>> x = torch.randn(2, 100, 256)
        >>> output = moe(x)
        >>> output.shape
        torch.Size([2, 100, 256])
    """

    def __init__(self,
                 embed_dims: int = 256,
                 feedforward_channels: int = 2048,
                 num_experts: int = 4,
                 threshold: float = 0.5,
                 gate_warmup_epochs: int = 6,
                 sparsity_loss_weight: float = 0.01,
                 balance_loss_weight: float = 0.01,
                 topk_inference: int = 2,
                 ffn_drop: float = 0.0,
                 init_cfg=None):
        super().__init__(init_cfg)

        self.embed_dims = embed_dims
        self.feedforward_channels = feedforward_channels
        self.num_experts = num_experts
        self.threshold = threshold
        self.gate_warmup_epochs = gate_warmup_epochs
        self.sparsity_loss_weight = sparsity_loss_weight
        self.balance_loss_weight = balance_loss_weight
        self.topk_inference = topk_inference
        self.ffn_drop = ffn_drop

        # ========================================
        # Router: Linear layer with negative bias
        # ========================================
        self.router = nn.Linear(embed_dims, num_experts)
        # Critical: Initialize bias to -2.0 so sigmoid(-2) ≈ 0.12 < threshold
        # This ensures all experts start "closed" to prevent OOM
        nn.init.zeros_(self.router.weight)
        nn.init.constant_(self.router.bias, -2.0)

        # ========================================
        # Experts: Split feedforward_channels evenly
        # ========================================
        expert_channels = feedforward_channels // num_experts
        self.experts = nn.ModuleList([
            FFN(embed_dims=embed_dims,
                feedforward_channels=expert_channels,
                num_fcs=2,
                ffn_drop=ffn_drop,
                add_identity=False)  # Residual handled externally
            for _ in range(num_experts)
        ])

        # Internal state for warmup scheduling and loss computation
        self._current_epoch = 0
        self._last_scores = None

    def set_epoch(self, epoch: int) -> None:
        """Set current epoch for warmup scheduling.

        Called by SetEpochInfoHook_MoE before each training epoch.

        Args:
            epoch (int): Current training epoch (0-indexed).
        """
        self._current_epoch = epoch

    def forward(self, x, identity=None):
        """Forward pass with Sigmoid gating.

        Args:
            x (Tensor): Input features of shape [B, Q, D].
            identity (Tensor, optional): Residual connection input.
                If None, uses x as identity.

        Returns:
            Tensor: Output features of shape [B, Q, D].
        """
        B, Q, D = x.shape

        # ========================================
        # 1. Compute router scores
        # ========================================
        router_logits = self.router(x)  # [B, Q, num_experts]
        scores = torch.sigmoid(router_logits)  # [B, Q, num_experts]

        # Store original scores for auxiliary loss computation
        # (even during warmup, so Router learns from gradient)
        self._last_scores = scores

        # ========================================
        # 2. Apply warmup override (Cosine Schedule)
        # ========================================
        if self.training and self._current_epoch < self.gate_warmup_epochs:
            # Cosine decay from 1.0 (full dense) to 0.0 (full sparse)
            # Cosine decays slower in early epochs, giving Router more time to learn
            # Comparison at 12-epoch warmup:
            #   Epoch 0: 1.0, Epoch 3: 0.93, Epoch 6: 0.75, Epoch 9: 0.43, Epoch 11: 0.07
            warmup_progress = self._current_epoch / self.gate_warmup_epochs
            gate_override = 0.5 * (1 + math.cos(math.pi * warmup_progress))
            scores_for_gate = scores * (1 - gate_override) + gate_override
        else:
            scores_for_gate = scores

        # ========================================
        # 3. Compute gates
        # ========================================
        if self.training:
            # Training: Use Straight-Through Estimator (STE)
            # Forward: hard gate (0 or 1)
            # Backward: gradient flows through soft scores
            gates_hard = (scores_for_gate > self.threshold).float()
            gates = gates_hard - scores_for_gate.detach() + scores_for_gate
        else:
            # Inference: Top-K for consistent latency
            _, topk_indices = torch.topk(scores, k=self.topk_inference, dim=-1)
            gates = torch.zeros_like(scores)
            gates.scatter_(-1, topk_indices, 1.0)

        # ========================================
        # 4. Expert computation
        # ========================================
        output = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            # gate_i: [B, Q, 1], combining on/off gate with score magnitude
            gate_i = gates[:, :, i:i+1] * scores[:, :, i:i+1]
            output = output + gate_i * expert(x)

        # ========================================
        # 5. Residual connection
        # ========================================
        if identity is None:
            identity = x
        return identity + output

    def get_auxiliary_loss(self) -> dict:
        """Compute MoE auxiliary losses.

        Returns:
            dict: Contains 'loss_moe_sparsity' and 'loss_moe_balance'.
                  Returns empty dict during warmup phase.
        """
        if self._last_scores is None:
            return {}

        # Skip auxiliary loss during warmup to let Router learn freely
        if self._current_epoch < self.gate_warmup_epochs:
            return {}

        scores = self._last_scores  # [B, Q, num_experts]

        # Sparsity loss: penalize total activation magnitude
        # Encourages the model to only activate necessary experts
        sparsity_loss = scores.sum(dim=-1).mean()

        # Balance loss: penalize uneven expert utilization
        # Variance of per-expert activation frequency
        expert_usage = scores.mean(dim=(0, 1))  # [num_experts]
        balance_loss = expert_usage.var()

        return {
            'loss_moe_sparsity': self.sparsity_loss_weight * sparsity_loss,
            'loss_moe_balance': self.balance_loss_weight * balance_loss,
        }

    def extra_repr(self) -> str:
        """Extra representation string."""
        return (f'embed_dims={self.embed_dims}, '
                f'feedforward_channels={self.feedforward_channels}, '
                f'num_experts={self.num_experts}, '
                f'threshold={self.threshold}, '
                f'gate_warmup_epochs={self.gate_warmup_epochs}')
