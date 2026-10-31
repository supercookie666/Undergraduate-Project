# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingCLIPv2: CLIP-style contrastive classification for open-vocabulary detection.

This module implements CLIP-style contrastive classification that projects
visual features to CLIP embedding space (512-d) instead of projecting text
to visual space (256-d). This preserves CLIP's pretrained semantic structure
for better novel class generalization.
"""
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Linear
from mmengine.model import constant_init
from mmengine.structures import InstanceData
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy, bbox_xyxy_to_cxcywh
from mmdet.utils import InstanceList, reduce_mean
from ..layers import inverse_sigmoid
from .grounding_dino_head import GroundingDINOHead


class CLIPStyleContrastiveEmbed(nn.Module):
    """CLIP-style contrastive classification with visual→CLIP space projection.

    This module projects visual features from decoder (256-d) to CLIP embedding
    space (512-d), then computes cosine similarity with CLIP text embeddings.
    This preserves CLIP's pretrained semantic structure for novel classes.

    Key differences from SentenceLevelContrastiveEmbed:
    - Projects visual to CLIP space (256→512) instead of text→visual (512→256)
    - Uses L2 normalization + cosine similarity (not scaled dot product)
    - CLIP-style learnable temperature (initialized to log(100))
    - No bias term (CLIP doesn't use bias in contrastive loss)

    Args:
        visual_dim (int): Visual feature dimension from decoder. Defaults to 256.
        clip_dim (int): CLIP embedding dimension. Defaults to 512.
        temperature_init (float): Initial value for learnable temperature.
            CLIP uses log(100) ≈ 4.6052. Defaults to 4.6052.
        temperature_learnable (bool): Whether temperature is learnable.
            Defaults to True.
        temperature_max (float): Maximum temperature value (for clamping).
            Defaults to 100.0 (log(100) ≈ 4.6).

    Example:
        >>> embed = CLIPStyleContrastiveEmbed(visual_dim=256, clip_dim=512)
        >>> visual = torch.randn(2, 900, 256)  # [B, Q, visual_dim]
        >>> text = torch.randn(80, 512)  # [C, clip_dim]
        >>> scores = embed(visual, text)
        >>> print(scores.shape)  # [2, 900, 80]
    """

    def __init__(self,
                 visual_dim: int = 256,
                 clip_dim: int = 512,
                 temperature_init: float = 4.6052,
                 temperature_learnable: bool = True,
                 temperature_max: float = 4.6052):
        super().__init__()

        self.visual_dim = visual_dim
        self.clip_dim = clip_dim
        self.temperature_max = temperature_max

        # Visual → CLIP space projection
        self.visual_projection = nn.Linear(visual_dim, clip_dim, bias=False)

        # Initialize with Xavier for stable training
        nn.init.xavier_uniform_(self.visual_projection.weight)

        # Learnable temperature (CLIP-style)
        if temperature_learnable:
            self.logit_scale = nn.Parameter(torch.tensor(temperature_init))
        else:
            self.register_buffer('logit_scale', torch.tensor(temperature_init))

    def forward(self,
                visual_feat: Tensor,
                text_embed: Tensor,
                num_classes: int = None) -> Tensor:
        """Forward pass with CLIP-style contrastive classification.

        Args:
            visual_feat (Tensor): Visual features from decoder.
                Shape: [batch, num_queries, visual_dim]
            text_embed (Tensor): CLIP text embeddings (NOT projected!).
                Shape: [num_classes, clip_dim] or [batch, num_classes, clip_dim]
            num_classes (int, optional): Number of classes. If None, inferred
                from text_embed. Kept for API compatibility.

        Returns:
            Tensor: Classification logits.
                Shape: [batch, num_queries, num_classes]
        """
        B, Q, _ = visual_feat.shape

        # 1. Project visual to CLIP space
        visual_projected = self.visual_projection(visual_feat)  # [B, Q, 512]

        # 2. L2 normalize both
        visual_norm = F.normalize(visual_projected, p=2, dim=-1)
        text_norm = F.normalize(text_embed, p=2, dim=-1)

        # 3. Expand text if needed
        if text_norm.dim() == 2:
            text_norm = text_norm.unsqueeze(0).expand(B, -1, -1)  # [B, C, 512]

        # 4. Cosine similarity: [B, Q, 512] @ [B, 512, C] → [B, Q, C]
        logits = torch.bmm(visual_norm, text_norm.transpose(-1, -2))

        # 5. Apply temperature with clamping for stability
        # Clamp to prevent extremely large logits
        logit_scale = self.logit_scale.clamp(max=self.temperature_max)
        logits = logits * logit_scale.exp()

        return logits


@MODELS.register_module()
class GroundingDINOHeadIndependentV2(GroundingDINOHead):
    """GroundingDINO head with CLIP-style contrastive classification.

    This head uses CLIPStyleContrastiveEmbed which:
    - Projects visual features to CLIP space (256→512)
    - Uses L2 normalization + cosine similarity
    - Preserves CLIP's pretrained semantic structure

    Key differences from GroundingDINOHeadIndependent:
    - Uses CLIPStyleContrastiveEmbed instead of SentenceLevelContrastiveEmbed
    - Expects raw CLIP embeddings (512-d) without projection
    - Better novel class generalization (theoretically)

    Args:
        contrastive_cfg (dict): Config for CLIPStyleContrastiveEmbed.
            Defaults to dict(visual_dim=256, clip_dim=512).
        num_classes (int): Number of classes. Defaults to 80.

    Example:
        >>> head = GroundingDINOHeadIndependentV2(
        ...     num_classes=80,
        ...     contrastive_cfg=dict(visual_dim=256, clip_dim=512))
    """

    def __init__(self,
                 contrastive_cfg: dict = None,
                 **kwargs):
        self.num_classes = kwargs.pop('num_classes', 80)

        if contrastive_cfg is None:
            contrastive_cfg = dict(visual_dim=256, clip_dim=512)
        self.contrastive_cfg = contrastive_cfg

        super().__init__(num_classes=self.num_classes,
                         contrastive_cfg=contrastive_cfg,
                         **kwargs)

    def _init_layers(self) -> None:
        """Initialize classification and regression branches."""
        # Use CLIPStyleContrastiveEmbed for classification
        fc_cls = CLIPStyleContrastiveEmbed(**self.contrastive_cfg)

        # Regression branch (same as parent)
        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, 4))
        reg_branch = nn.Sequential(*reg_branch)

        # Create branches for each decoder layer
        if self.share_pred_layer:
            self.cls_branches = nn.ModuleList(
                [fc_cls for _ in range(self.num_pred_layer)])
            self.reg_branches = nn.ModuleList(
                [reg_branch for _ in range(self.num_pred_layer)])
        else:
            import copy
            self.cls_branches = nn.ModuleList([
                copy.deepcopy(fc_cls) for _ in range(self.num_pred_layer)
            ])
            self.reg_branches = nn.ModuleList([
                copy.deepcopy(reg_branch) for _ in range(self.num_pred_layer)
            ])

    def init_weights(self) -> None:
        """Initialize weights of the head."""
        for m in self.reg_branches:
            constant_init(m[-1], 0, bias=0)
        nn.init.constant_(self.reg_branches[0][-1].bias.data[2:], -2.0)
        if self.as_two_stage:
            for m in self.reg_branches:
                nn.init.constant_(m[-1].bias.data[2:], 0.0)

    def forward(self,
                hidden_states: Tuple[Tensor],
                references: List[Tensor],
                memory_text: Tensor,
                num_classes: int,
                **kwargs) -> Tuple[Tensor, Tensor]:
        """Forward function.

        Args:
            hidden_states (Tuple[Tensor]): Hidden states from decoder layers.
            references (List[Tensor]): Reference points for each layer.
            memory_text (Tensor): CLIP text embeddings [C, 512] or [B, C, 512].
                NOTE: This should be raw CLIP embeddings, NOT projected!
            num_classes (int): Number of classes.

        Returns:
            Tuple[Tensor, Tensor]: (cls_scores, bbox_preds)
                - cls_scores: [num_layers, B, Q, C]
                - bbox_preds: [num_layers, B, Q, 4]
        """
        all_cls_scores = []
        all_bbox_preds = []

        for layer_id in range(len(hidden_states)):
            reference = references[layer_id]
            reference = inverse_sigmoid(reference)

            hidden_state = hidden_states[layer_id]

            # Classification with CLIP-style contrastive
            cls_score = self.cls_branches[layer_id](
                visual_feat=hidden_state,
                text_embed=memory_text,
                num_classes=num_classes)

            # Bbox regression
            tmp_reg_preds = self.reg_branches[layer_id](hidden_state)

            if reference.shape[-1] == 4:
                tmp_reg_preds += reference
            else:
                assert reference.shape[-1] == 2
                tmp_reg_preds[..., :2] += reference

            bbox_pred = tmp_reg_preds.sigmoid()

            all_cls_scores.append(cls_score)
            all_bbox_preds.append(bbox_pred)

        all_cls_scores = torch.stack(all_cls_scores)
        all_bbox_preds = torch.stack(all_bbox_preds)

        return all_cls_scores, all_bbox_preds

    def loss(self,
             hidden_states: Tensor,
             references: List[Tensor],
             memory_text: Tensor,
             text_token_mask: Tensor,
             enc_outputs_class: Tensor,
             enc_outputs_coord: Tensor,
             batch_data_samples: SampleList,
             dn_meta: Dict[str, int],
             num_classes: int) -> dict:
        """Calculate losses.

        Args:
            hidden_states: Decoder hidden states.
            references: Reference points.
            memory_text: CLIP text embeddings (raw, 512-d).
            text_token_mask: Text mask (for compatibility).
            enc_outputs_class: Encoder classification outputs.
            enc_outputs_coord: Encoder bbox outputs.
            batch_data_samples: Batch data samples.
            dn_meta: Denoising meta info.
            num_classes: Number of classes.

        Returns:
            dict: Loss components.
        """
        all_cls_scores, all_bbox_preds = self(
            hidden_states, references, memory_text, num_classes)

        self.text_masks = text_token_mask

        batch_gt_instances = []
        batch_img_metas = []
        for data_sample in batch_data_samples:
            batch_gt_instances.append(data_sample.gt_instances)
            batch_img_metas.append(data_sample.metainfo)

        losses = self.loss_by_feat(
            all_layers_cls_scores=all_cls_scores,
            all_layers_bbox_preds=all_bbox_preds,
            enc_cls_scores=enc_outputs_class,
            enc_bbox_preds=enc_outputs_coord,
            batch_gt_instances=batch_gt_instances,
            batch_img_metas=batch_img_metas,
            dn_meta=dn_meta)

        return losses

    def predict(self,
                hidden_states: Tensor = None,
                references: List[Tensor] = None,
                memory_text: Tensor = None,
                text_token_mask: Tensor = None,
                batch_data_samples: SampleList = None,
                rescale: bool = True,
                num_classes: int = None,
                **kwargs) -> InstanceList:
        """Predict method.

        Args:
            hidden_states: Decoder hidden states.
            references: Reference points.
            memory_text: CLIP text embeddings (raw, 512-d).
            text_token_mask: Text mask (for compatibility).
            batch_data_samples: Batch data samples.
            rescale: Whether to rescale boxes.
            num_classes: Number of classes.

        Returns:
            InstanceList: Detection results.
        """
        if num_classes is None:
            num_classes = memory_text.shape[0] if memory_text.dim() == 2 else memory_text.shape[1]

        outs = self(hidden_states, references, memory_text, num_classes)
        all_cls_scores, all_bbox_preds = outs

        batch_img_metas = [
            data_samples.metainfo for data_samples in batch_data_samples
        ]

        predictions = self.predict_by_feat(
            all_cls_scores,
            all_bbox_preds,
            batch_img_metas=batch_img_metas,
            batch_token_positive_maps=None,
            rescale=rescale)

        return predictions

    def predict_by_feat(self,
                        all_layers_cls_scores: Tensor,
                        all_layers_bbox_preds: Tensor,
                        batch_img_metas: List[Dict],
                        batch_token_positive_maps: Optional[List[dict]] = None,
                        rescale: bool = False) -> InstanceList:
        """Transform outputs to detection results."""
        cls_scores = all_layers_cls_scores[-1]
        bbox_preds = all_layers_bbox_preds[-1]
        result_list = []

        for img_id in range(len(batch_img_metas)):
            cls_score = cls_scores[img_id]
            bbox_pred = bbox_preds[img_id]
            img_meta = batch_img_metas[img_id]

            results = self._predict_by_feat_single(
                cls_score, bbox_pred,
                token_positive_maps=None,
                img_meta=img_meta,
                rescale=rescale)
            result_list.append(results)

        return result_list

    def _predict_by_feat_single(self,
                                cls_score: Tensor,
                                bbox_pred: Tensor,
                                token_positive_maps: dict,
                                img_meta: dict,
                                rescale: bool = True) -> InstanceData:
        """Transform single image features to detection results."""
        assert len(cls_score) == len(bbox_pred)
        max_per_img = self.test_cfg.get('max_per_img', len(cls_score))
        img_shape = img_meta['img_shape']

        cls_score = cls_score.sigmoid()

        # Get top-k across all (query, class) pairs
        scores, indexes = cls_score.view(-1).topk(max_per_img)
        num_classes = cls_score.shape[-1]

        det_labels = indexes % num_classes
        bbox_index = indexes // num_classes
        bbox_pred = bbox_pred[bbox_index]

        det_bboxes = bbox_cxcywh_to_xyxy(bbox_pred)
        det_bboxes[:, 0::2] = det_bboxes[:, 0::2] * img_shape[1]
        det_bboxes[:, 1::2] = det_bboxes[:, 1::2] * img_shape[0]
        det_bboxes[:, 0::2].clamp_(min=0, max=img_shape[1])
        det_bboxes[:, 1::2].clamp_(min=0, max=img_shape[0])

        if rescale:
            assert img_meta.get('scale_factor') is not None
            det_bboxes /= det_bboxes.new_tensor(
                img_meta['scale_factor']).repeat((1, 2))

        results = InstanceData()
        results.bboxes = det_bboxes
        results.scores = scores
        results.labels = det_labels

        return results

    def _get_targets_single(self,
                            cls_score: Tensor,
                            bbox_pred: Tensor,
                            gt_instances: InstanceData,
                            img_meta: dict) -> tuple:
        """Get targets for single image."""
        num_classes = cls_score.shape[-1]
        num_bboxes = bbox_pred.size(0)

        img_h, img_w = img_meta['img_shape']
        factor = bbox_pred.new_tensor([img_w, img_h, img_w, img_h]).unsqueeze(0)
        bbox_pred_unnorm = bbox_cxcywh_to_xyxy(bbox_pred) * factor

        pred_instances = InstanceData(scores=cls_score, bboxes=bbox_pred_unnorm)

        assign_result = self.assigner.assign(
            pred_instances=pred_instances,
            gt_instances=gt_instances,
            img_meta=img_meta)

        gt_bboxes = gt_instances.bboxes
        gt_labels = gt_instances.labels

        pos_inds = torch.nonzero(
            assign_result.gt_inds > 0, as_tuple=False).squeeze(-1).unique()
        neg_inds = torch.nonzero(
            assign_result.gt_inds == 0, as_tuple=False).squeeze(-1).unique()
        pos_assigned_gt_inds = assign_result.gt_inds[pos_inds] - 1
        pos_gt_bboxes = gt_bboxes[pos_assigned_gt_inds.long(), :]

        # One-hot labels
        labels = bbox_pred.new_full(
            (num_bboxes, num_classes), 0, dtype=torch.float32)
        label_weights = bbox_pred.new_zeros((num_bboxes, num_classes))

        if len(pos_inds) > 0:
            for idx in range(len(pos_inds)):
                query_idx = pos_inds[idx]
                gt_idx = pos_assigned_gt_inds[idx]
                class_idx = gt_labels[gt_idx].long()
                labels[query_idx, class_idx] = 1.0
                label_weights[query_idx, :] = 1.0

        if len(neg_inds) > 0:
            label_weights[neg_inds, :] = 1.0

        bbox_targets = torch.zeros_like(bbox_pred)
        bbox_weights = torch.zeros_like(bbox_pred)
        bbox_weights[pos_inds] = 1.0

        if len(pos_inds) > 0:
            pos_gt_bboxes_norm = bbox_xyxy_to_cxcywh(pos_gt_bboxes) / factor
            bbox_targets[pos_inds] = pos_gt_bboxes_norm.to(bbox_targets.dtype)

        return labels, label_weights, bbox_targets, bbox_weights, pos_inds, neg_inds

    def loss_by_feat_single(self,
                            cls_scores: Tensor,
                            bbox_preds: Tensor,
                            batch_gt_instances: InstanceList,
                            batch_img_metas: List[dict]) -> Tuple[Tensor]:
        """Loss for single decoder layer."""
        from mmdet.models.losses import QualityFocalLoss

        num_imgs = cls_scores.size(0)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        bbox_preds_list = [bbox_preds[i] for i in range(num_imgs)]

        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,
                                           batch_gt_instances, batch_img_metas)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg) = cls_reg_targets

        labels = torch.stack(labels_list, 0)
        label_weights = torch.stack(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        cls_scores = cls_scores.reshape(-1, cls_scores.size(-1))
        labels = labels.reshape(-1, labels.size(-1))
        label_weights = label_weights.reshape(-1, label_weights.size(-1))

        cls_avg_factor = num_total_pos * 1.0 + num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(cls_scores.new_tensor([cls_avg_factor]))
        cls_avg_factor = max(cls_avg_factor, 1)

        if isinstance(self.loss_cls, QualityFocalLoss):
            raise NotImplementedError(
                'QualityFocalLoss for GroundingDINOHeadIndependentV2 is not supported.')
        else:
            loss_cls = self.loss_cls(
                cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        bbox_preds_flatten = bbox_preds.reshape(-1, 4)

        factors = []
        for img_meta, bbox_pred in zip(batch_img_metas, bbox_preds):
            img_h, img_w = img_meta['img_shape']
            factor = bbox_pred.new_tensor([img_w, img_h, img_w,
                                           img_h]).unsqueeze(0).repeat(
                                               bbox_pred.size(0), 1)
            factors.append(factor)
        factors = torch.cat(factors, 0)

        bboxes = bbox_cxcywh_to_xyxy(bbox_preds_flatten) * factors
        bboxes_gt = bbox_cxcywh_to_xyxy(bbox_targets) * factors

        loss_iou = self.loss_iou(
            bboxes, bboxes_gt, bbox_weights, avg_factor=num_total_pos)

        loss_bbox = self.loss_bbox(
            bbox_preds_flatten, bbox_targets, bbox_weights, avg_factor=num_total_pos)

        return loss_cls, loss_bbox, loss_iou

    def _get_dn_targets_single(self,
                               gt_instances: InstanceData,
                               img_meta: dict,
                               dn_meta: dict) -> tuple:
        """Get DN targets for single image."""
        num_groups = dn_meta['num_denoising_groups']
        num_denoising_queries = dn_meta['num_denoising_queries']
        num_queries_each_group = num_denoising_queries // num_groups

        device = gt_instances.bboxes.device
        gt_bboxes = gt_instances.bboxes
        gt_labels = gt_instances.labels
        num_gt = len(gt_bboxes)

        num_classes = self.num_classes

        if num_gt > 0:
            t = torch.arange(num_gt, dtype=torch.long, device=device)
            t = t.unsqueeze(0).repeat(num_groups, 1)

            if num_gt <= num_queries_each_group // 2:
                pos_assigned_gt_inds = t.flatten()
                pos_inds = torch.arange(
                    num_groups, dtype=torch.long, device=device)
                pos_inds = pos_inds.unsqueeze(1) * num_queries_each_group + t
                pos_inds = pos_inds.flatten()
            else:
                pos_assigned_gt_inds = t.flatten()
                pos_inds = torch.arange(
                    num_groups, dtype=torch.long, device=device)
                pos_inds = pos_inds.unsqueeze(1) * num_queries_each_group + t
                pos_inds = pos_inds.flatten()
        else:
            pos_inds = pos_assigned_gt_inds = \
                gt_bboxes.new_tensor([], dtype=torch.long)

        neg_inds = pos_inds + num_queries_each_group // 2

        labels = gt_bboxes.new_full(
            (num_denoising_queries, num_classes), 0, dtype=torch.float32)

        if len(pos_inds) > 0:
            for idx in range(len(pos_inds)):
                query_idx = pos_inds[idx]
                gt_idx = pos_assigned_gt_inds[idx]
                class_idx = gt_labels[gt_idx].long()
                labels[query_idx, class_idx] = 1.0

        label_weights = gt_bboxes.new_ones(num_denoising_queries)

        bbox_targets = torch.zeros(num_denoising_queries, 4, device=device)
        bbox_weights = torch.zeros(num_denoising_queries, 4, device=device)
        bbox_weights[pos_inds] = 1.0

        img_h, img_w = img_meta['img_shape']
        factor = gt_bboxes.new_tensor([img_w, img_h, img_w,
                                       img_h]).unsqueeze(0)
        gt_bboxes_normalized = gt_bboxes / factor
        gt_bboxes_normalized_cxcywh = bbox_xyxy_to_cxcywh(gt_bboxes_normalized)

        if len(pos_inds) > 0:
            bbox_targets[pos_inds] = gt_bboxes_normalized_cxcywh[
                pos_assigned_gt_inds]

        return (labels, label_weights, bbox_targets, bbox_weights, pos_inds,
                neg_inds)

    def _loss_dn_single(self,
                        dn_cls_scores: Tensor,
                        dn_bbox_preds: Tensor,
                        batch_gt_instances: InstanceList,
                        batch_img_metas: List[dict],
                        dn_meta: Dict[str, int]) -> Tuple[Tensor]:
        """Compute DN losses for single layer."""
        from mmdet.models.losses import QualityFocalLoss

        cls_reg_targets = self.get_dn_targets(batch_gt_instances,
                                              batch_img_metas, dn_meta)
        (labels_list, label_weights_list, bbox_targets_list,
         bbox_weights_list, num_total_pos,
         num_total_neg) = cls_reg_targets

        labels = torch.stack(labels_list, 0)
        label_weights = torch.stack(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        dn_cls_scores = dn_cls_scores.reshape(-1, dn_cls_scores.size(-1))
        labels = labels.reshape(-1, labels.size(-1))

        # Expand label_weights to match cls_scores
        num_classes = dn_cls_scores.size(-1)
        label_weights = label_weights.reshape(-1, 1).expand(-1, num_classes)

        cls_avg_factor = num_total_pos * 1.0 + num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(dn_cls_scores.new_tensor([cls_avg_factor]))
        cls_avg_factor = max(cls_avg_factor, 1)

        if isinstance(self.loss_cls, QualityFocalLoss):
            raise NotImplementedError(
                'QualityFocalLoss for GroundingDINOHeadIndependentV2 is not supported.')
        else:
            loss_cls = self.loss_cls(
                dn_cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        dn_bbox_preds = dn_bbox_preds.reshape(-1, 4)

        factors = []
        for img_meta, bbox_pred in zip(batch_img_metas,
                                       dn_bbox_preds.split(
                                           [dn_meta['num_denoising_queries']] *
                                           len(batch_img_metas), 0)):
            img_h, img_w = img_meta['img_shape']
            factor = bbox_pred.new_tensor([img_w, img_h, img_w,
                                           img_h]).unsqueeze(0).repeat(
                                               bbox_pred.size(0), 1)
            factors.append(factor)
        factors = torch.cat(factors, 0)

        bboxes = bbox_cxcywh_to_xyxy(dn_bbox_preds) * factors
        bboxes_gt = bbox_cxcywh_to_xyxy(bbox_targets) * factors

        loss_iou = self.loss_iou(
            bboxes, bboxes_gt, bbox_weights, avg_factor=num_total_pos)

        loss_bbox = self.loss_bbox(
            dn_bbox_preds, bbox_targets, bbox_weights, avg_factor=num_total_pos)

        return loss_cls, loss_bbox, loss_iou
