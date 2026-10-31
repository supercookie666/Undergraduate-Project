# Copyright (c) OpenMMLab. All rights reserved.
import math
from typing import List, Tuple

import torch
import torch.nn as nn
from mmcv.cnn import Linear
from torch import Tensor

from mmdet.registry import MODELS
from ..layers import inverse_sigmoid
from .sentence_level_contrastive import GroundingDINOHeadIndependent


@MODELS.register_module()
class GroundingDINOHeadIndependentTaskAdapter(
        GroundingDINOHeadIndependent):
    """Sentence-level head with an opt-in cls readout adapter.

    The adapter is only applied inside decoder readout and does not affect the
    encoder proposal or top-k selection path. This keeps the base model
    behavior unchanged unless the new head type is explicitly selected.

    Args:
        adapter_type (str): Adapter structure. Supports ``"linear"`` and
            ``"low_rank"``. Defaults to ``"linear"``.
        adapter_rank (int): Bottleneck rank for the low-rank adapter.
            Defaults to 8.
        adapter_layer_index (int): Zero-based decoder layer index where the
            adapter is applied. Defaults to 0.
        adapter_beta_init (float): Initial value of the adapter residual scale.
            Defaults to 0.0.
        adapter_zero_init (bool): Whether to zero-initialize the residual
            branch so the head starts as an exact identity. Defaults to True.
    """

    def __init__(self,
                 adapter_type: str = 'linear',
                 adapter_rank: int = 8,
                 adapter_layer_index: int = 0,
                 adapter_beta_init: float = 0.0,
                 adapter_zero_init: bool = True,
                 **kwargs) -> None:
        if adapter_type not in {'linear', 'low_rank'}:
            raise ValueError(
                'adapter_type must be "linear" or "low_rank", '
                f'but got {adapter_type!r}.')
        if adapter_rank <= 0:
            raise ValueError(
                f'adapter_rank must be positive, but got {adapter_rank}.')
        if adapter_layer_index < 0:
            raise ValueError(
                'adapter_layer_index must be non-negative, '
                f'but got {adapter_layer_index}.')

        self.adapter_type = adapter_type
        self.adapter_rank = adapter_rank
        self.adapter_layer_index = adapter_layer_index
        self.adapter_beta_init = float(adapter_beta_init)
        self.adapter_zero_init = adapter_zero_init
        super().__init__(**kwargs)
        if self.adapter_layer_index >= self.num_pred_layer:
            raise ValueError(
                'adapter_layer_index must be smaller than num_pred_layer, '
                f'but got {self.adapter_layer_index} for '
                f'num_pred_layer={self.num_pred_layer}.')

    def _init_layers(self) -> None:
        """Initialize the base head and the adapter branch."""
        super()._init_layers()
        self.task_adapter = self._build_task_adapter()
        self.task_adapter_beta = nn.Parameter(
            torch.tensor(self.adapter_beta_init, dtype=torch.float32))

    def _build_task_adapter(self) -> nn.Module:
        """Build one adapter module for cls residual correction."""
        if self.adapter_type == 'linear':
            adapter = Linear(self.embed_dims, self.embed_dims)
            if self.adapter_zero_init:
                nn.init.zeros_(adapter.weight)
                nn.init.zeros_(adapter.bias)
            return adapter

        adapter = nn.Sequential(
            Linear(self.embed_dims, self.adapter_rank),
            nn.GELU(),
            Linear(self.adapter_rank, self.embed_dims),
        )
        if self.adapter_zero_init:
            nn.init.zeros_(adapter[-1].weight)
            nn.init.zeros_(adapter[-1].bias)
        return adapter

    def _compute_adapter_logits(self, delta: Tensor,
                                class_embeddings: Tensor) -> Tensor:
        """Project adapter features to class logits in sentence space."""
        if class_embeddings.dim() == 2:
            class_embeddings = class_embeddings.unsqueeze(0).expand(
                delta.size(0), -1, -1)
        return torch.bmm(delta, class_embeddings.transpose(1, 2)) / math.sqrt(
            delta.shape[-1])

    def forward(self, hidden_states: Tuple[Tensor], references: List[Tensor],
                memory_text: Tensor, num_classes: int,
                **kwargs) -> Tuple[Tensor, Tensor]:
        """Forward decoder layers with an optional cls residual adapter."""
        all_cls_scores = []
        all_bbox_preds = []

        for layer_id in range(len(hidden_states)):
            reference = inverse_sigmoid(references[layer_id])
            hidden_state = hidden_states[layer_id]

            cls_score = self.cls_branches[layer_id](
                visual_feat=hidden_state,
                class_embeddings=memory_text,
                num_classes=num_classes)
            if layer_id == self.adapter_layer_index:
                delta = self.task_adapter(hidden_state)
                delta_logits = self._compute_adapter_logits(delta, memory_text)
                cls_score = cls_score + self.task_adapter_beta * delta_logits

            tmp_reg_preds = self.reg_branches[layer_id](hidden_state)
            if reference.shape[-1] == 4:
                tmp_reg_preds += reference
            else:
                assert reference.shape[-1] == 2
                tmp_reg_preds[..., :2] += reference
            bbox_pred = tmp_reg_preds.sigmoid()

            all_cls_scores.append(cls_score)
            all_bbox_preds.append(bbox_pred)

        return torch.stack(all_cls_scores), torch.stack(all_bbox_preds)
