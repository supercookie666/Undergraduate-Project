# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingCLIPv3 simple head with pre-topk alignment hooks."""

import torch
from torch import Tensor

from mmdet.models.losses.focal_loss import py_sigmoid_focal_loss
from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy, bbox_overlaps

from .grounding_dino_head_v3_simple import GroundingDINOHeadIndependentV3Simple


@MODELS.register_module()
class GroundingDINOHeadIndependentV3SimpleAlign(
        GroundingDINOHeadIndependentV3Simple):
    """Head variant that adds pre-topk alignment loss."""

    def loss(self, hidden_states: Tensor, references, memory_text: Tensor,
             text_token_mask: Tensor, enc_outputs_class: Tensor,
             enc_outputs_coord: Tensor, batch_data_samples: SampleList,
             dn_meta: dict, num_classes: int, pre_topk_data=None,
             **kwargs) -> dict:
        losses = super().loss(
            hidden_states=hidden_states,
            references=references,
            memory_text=memory_text,
            text_token_mask=text_token_mask,
            enc_outputs_class=enc_outputs_class,
            enc_outputs_coord=enc_outputs_coord,
            batch_data_samples=batch_data_samples,
            dn_meta=dn_meta,
            num_classes=num_classes,
            **kwargs)

        if pre_topk_data is not None:
            losses["loss_align_pre_topk"] = self._compute_pre_topk_align_loss(
                pre_topk_data, batch_data_samples)

        return losses

    def _compute_pre_topk_align_loss(self, pre_topk_data: dict,
                                     batch_data_samples: SampleList) -> Tensor:
        """Compute pre-topk alignment loss with per-class sigmoid focal loss.

        Uses Focal Loss instead of softmax CE to avoid mutual exclusion
        between classes and prevent visual projection space collapse.
        """
        all_enc_scores = pre_topk_data["all_enc_scores"]
        enc_outputs_coord = pre_topk_data["enc_outputs_coord"]
        valid_mask_all = pre_topk_data["valid_mask"]
        text_token_mask = pre_topk_data["text_token_mask"]
        align_loss_weight = pre_topk_data["align_loss_weight"]
        align_iou_threshold = pre_topk_data["align_iou_threshold"]
        align_max_pos_per_gt = pre_topk_data["align_max_pos_per_gt"]
        num_classes = all_enc_scores.shape[-1]

        all_gt_losses = []

        for img_idx, data_sample in enumerate(batch_data_samples):
            gt_bboxes = data_sample.gt_instances.bboxes
            gt_labels = data_sample.gt_instances.labels
            if len(gt_labels) == 0:
                continue

            valid_mask = valid_mask_all[img_idx]
            if not valid_mask.any():
                continue

            img_h, img_w = data_sample.metainfo["img_shape"][:2]
            proposals_cxcywh = enc_outputs_coord[img_idx]
            proposals_xyxy = bbox_cxcywh_to_xyxy(proposals_cxcywh)
            proposals_xyxy[:, 0::2] *= img_w
            proposals_xyxy[:, 1::2] *= img_h

            ious = bbox_overlaps(proposals_xyxy[valid_mask], gt_bboxes)
            scores_this_img = all_enc_scores[img_idx, valid_mask]

            for gt_idx in range(len(gt_labels)):
                gt_ious = ious[:, gt_idx]
                pos_for_gt = gt_ious >= align_iou_threshold

                if not pos_for_gt.any():
                    best_idx = gt_ious.argmax()
                    if gt_ious[best_idx] > 0:
                        pos_for_gt[best_idx] = True
                    else:
                        continue

                if (align_max_pos_per_gt > 0 and
                        pos_for_gt.sum() > align_max_pos_per_gt):
                    pos_indices = pos_for_gt.nonzero(as_tuple=True)[0]
                    _, topk_select = gt_ious[pos_indices].topk(
                        align_max_pos_per_gt)
                    pos_for_gt = torch.zeros_like(pos_for_gt)
                    pos_for_gt[pos_indices[topk_select]] = True

                pos_scores = scores_this_img[pos_for_gt]  # [num_pos, C]
                gt_label = gt_labels[gt_idx]

                # Slice to valid classes only so invalid channels
                # don't dilute loss via reduction='mean' denominator
                if text_token_mask is not None:
                    if text_token_mask.dim() == 2:
                        valid_cls = text_token_mask[img_idx]
                    else:
                        valid_cls = text_token_mask
                    assert bool(valid_cls[gt_label]), (
                        f"GT label {gt_label} maps to a masked-out class")
                    # Remap gt_label to index within valid classes
                    valid_indices = valid_cls.nonzero(as_tuple=True)[0]
                    gt_label_in_valid = (valid_indices == gt_label).nonzero(
                        as_tuple=True)[0].item()
                    pos_scores = pos_scores[:, valid_cls]
                    target = torch.zeros_like(pos_scores)
                    target[:, gt_label_in_valid] = 1.0
                else:
                    target = torch.zeros_like(pos_scores)
                    target[:, gt_label] = 1.0

                # Per-class sigmoid focal loss (no mutual exclusion)
                loss_this_gt = py_sigmoid_focal_loss(
                    pos_scores, target,
                    gamma=2.0, alpha=0.25,
                    reduction='mean')
                all_gt_losses.append(loss_this_gt)

        if not all_gt_losses:
            return all_enc_scores.sum() * 0.0

        return torch.stack(all_gt_losses).mean() * align_loss_weight

