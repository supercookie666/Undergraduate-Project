# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingCLIPv3 simple head with raw CLIP classification."""

import copy
import math
import weakref
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Linear
from mmengine.model import constant_init
from torch import Tensor

from mmdet.registry import MODELS
from ..layers import inverse_sigmoid
from .sentence_level_contrastive import GroundingDINOHeadIndependent


class SharedRawClipContrastiveEmbed(nn.Module):
    """Contrastive classification with an externally shared visual projector."""

    def __init__(self,
                 visual_dim: int = 256,
                 clip_dim: int = 768,
                 temperature_init: float = math.log(1 / 0.07),
                 temperature_max: float = math.log(100.0)) -> None:
        super().__init__()
        self.visual_dim = visual_dim
        self.clip_dim = clip_dim
        self.temperature_max = temperature_max
        self._visual_projection_ref: Optional[weakref.ReferenceType] = None
        self.logit_scale = nn.Parameter(torch.tensor(float(temperature_init)))

    def set_visual_projection(self, visual_projection: nn.Linear) -> None:
        """Attach the detector-owned shared visual projection module."""
        self._visual_projection_ref = weakref.ref(visual_projection)

    @property
    def visual_projection(self) -> Optional[nn.Linear]:
        """Return the detector-owned visual projection without registering it."""
        if self._visual_projection_ref is None:
            return None
        return self._visual_projection_ref()

    def forward(self,
                visual_feat: Tensor,
                text_embed: Tensor,
                num_classes: Optional[int] = None) -> Tensor:
        """Compute CLIP-space cosine logits for decoder or encoder queries."""
        visual_projection = self.visual_projection
        if visual_projection is None:
            raise RuntimeError("visual_projection must be set before forward")

        batch_size = visual_feat.size(0)
        visual_norm = F.normalize(visual_projection(visual_feat), dim=-1)
        text_norm = F.normalize(text_embed, dim=-1)

        if text_norm.dim() == 2:
            text_norm = text_norm.unsqueeze(0).expand(batch_size, -1, -1)

        logits = torch.bmm(visual_norm, text_norm.transpose(-1, -2))
        logits = logits * self.logit_scale.clamp(
            max=self.temperature_max).exp()
        return logits


@MODELS.register_module()
class GroundingDINOHeadIndependentV3Simple(GroundingDINOHeadIndependent):
    """GroundingDINO head using shared raw-CLIP classification."""

    def _supports_layerwise_rank_preserve(self) -> bool:
        """Raw-CLIP head is excluded from the first sentence-level rollout."""
        return False

    def __init__(self, contrastive_cfg: Optional[dict] = None, **kwargs):
        self.num_classes = kwargs.pop("num_classes", 80)
        if contrastive_cfg is None:
            contrastive_cfg = dict(visual_dim=256, clip_dim=768)
        self.contrastive_cfg = contrastive_cfg
        super().__init__(num_classes=self.num_classes,
                         contrastive_cfg=contrastive_cfg,
                         **kwargs)

    def _init_layers(self) -> None:
        """Initialize a shared-projector classifier and bbox regressors."""
        fc_cls = SharedRawClipContrastiveEmbed(**self.contrastive_cfg)

        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, 4))
        reg_branch = nn.Sequential(*reg_branch)

        if self.share_pred_layer:
            self.cls_branches = nn.ModuleList(
                [fc_cls for _ in range(self.num_pred_layer)])
            self.reg_branches = nn.ModuleList(
                [reg_branch for _ in range(self.num_pred_layer)])
        else:
            self.cls_branches = nn.ModuleList([
                copy.deepcopy(fc_cls) for _ in range(self.num_pred_layer)
            ])
            self.reg_branches = nn.ModuleList([
                copy.deepcopy(reg_branch) for _ in range(self.num_pred_layer)
            ])

    def set_shared_classifier(self, visual_projection: nn.Linear) -> None:
        """Attach the detector-owned shared projection to every cls branch."""
        for cls_branch in self.cls_branches:
            cls_branch.set_visual_projection(visual_projection)

    def init_weights(self) -> None:
        """Initialize bbox regression branches."""
        for reg_branch in self.reg_branches:
            constant_init(reg_branch[-1], 0, bias=0)
        nn.init.constant_(self.reg_branches[0][-1].bias.data[2:], -2.0)
        if self.as_two_stage:
            for reg_branch in self.reg_branches:
                nn.init.constant_(reg_branch[-1].bias.data[2:], 0.0)

    def forward(self,
                hidden_states: Tensor,
                references: List[Tensor],
                memory_text: Tensor,
                num_classes: int,
                **kwargs) -> Tuple[Tensor, Tensor]:
        """Predict class logits and boxes from decoder hidden states."""
        all_cls_scores = []
        all_bbox_preds = []

        for layer_id in range(len(hidden_states)):
            reference = inverse_sigmoid(references[layer_id])
            hidden_state = hidden_states[layer_id]

            cls_score = self.cls_branches[layer_id](
                visual_feat=hidden_state,
                text_embed=memory_text,
                num_classes=num_classes)

            bbox_delta = self.reg_branches[layer_id](hidden_state)
            if reference.shape[-1] == 4:
                bbox_delta += reference
            else:
                assert reference.shape[-1] == 2
                bbox_delta[..., :2] += reference

            all_cls_scores.append(cls_score)
            all_bbox_preds.append(bbox_delta.sigmoid())

        return torch.stack(all_cls_scores), torch.stack(all_bbox_preds)
