# Copyright (c) OpenMMLab. All rights reserved.
"""Dual-output head using separate hidden states for cls and reg."""

from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.utils import InstanceList
from ..layers import inverse_sigmoid
from .grounding_dino_head_v3_simple import GroundingDINOHeadIndependentV3Simple


@MODELS.register_module()
class GroundingDINOHeadDualOutput(GroundingDINOHeadIndependentV3Simple):
    """Head that uses text-aligned states for cls and loc states for reg."""

    def forward(self,
                hidden_states_cls: Tensor,
                hidden_states_loc: Tensor,
                references: List[Tensor],
                memory_text: Tensor,
                num_classes: int,
                **kwargs) -> Tuple[Tensor, Tensor]:
        """Predict class logits from cls states and boxes from loc states."""
        all_cls_scores = []
        all_bbox_preds = []

        for layer_id in range(len(hidden_states_cls)):
            reference = inverse_sigmoid(references[layer_id])

            # Classification uses text-aligned hidden state
            cls_score = self.cls_branches[layer_id](
                visual_feat=hidden_states_cls[layer_id],
                text_embed=memory_text,
                num_classes=num_classes)

            # Regression uses spatially-refined hidden state
            bbox_delta = self.reg_branches[layer_id](
                hidden_states_loc[layer_id])
            if reference.shape[-1] == 4:
                bbox_delta += reference
            else:
                assert reference.shape[-1] == 2
                bbox_delta[..., :2] += reference

            all_cls_scores.append(cls_score)
            all_bbox_preds.append(bbox_delta.sigmoid())

        return torch.stack(all_cls_scores), torch.stack(all_bbox_preds)

    def loss(self, hidden_states_cls: Tensor, hidden_states: Tensor,
             references: List[Tensor], memory_text: Tensor,
             text_token_mask: Tensor, enc_outputs_class: Tensor,
             enc_outputs_coord: Tensor, batch_data_samples: SampleList,
             dn_meta: Dict[str, int], num_classes: int,
             **kwargs) -> dict:
        """Loss with dual hidden states.

        Args:
            hidden_states_cls: Text-aligned states [num_layers, bs, nq, dim].
            hidden_states: Loc states [num_layers, bs, nq, dim].
            references: Reference points per layer.
            memory_text: Class text embeddings.
            text_token_mask: Text mask.
            enc_outputs_class: Encoder classification outputs.
            enc_outputs_coord: Encoder coordinate outputs.
            batch_data_samples: Batch data samples with GT.
            dn_meta: Denoising metadata.
            num_classes: Number of classes.
        """
        all_cls_scores, all_bbox_preds = self(
            hidden_states_cls, hidden_states, references,
            memory_text, num_classes)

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
                hidden_states_cls: Tensor = None,
                hidden_states: Tensor = None,
                references: List[Tensor] = None,
                memory_text: Tensor = None,
                text_token_mask: Tensor = None,
                batch_data_samples: SampleList = None,
                rescale: bool = True,
                num_classes: int = None,
                use_decoder_layer: Optional[int] = None,
                **kwargs) -> InstanceList:
        """Predict with dual hidden states."""
        if num_classes is None:
            num_classes = memory_text.shape[-2]

        all_cls_scores, all_bbox_preds = self(
            hidden_states_cls, hidden_states, references,
            memory_text, num_classes)

        batch_img_metas = [
            data_samples.metainfo for data_samples in batch_data_samples
        ]

        predictions = self.predict_by_feat(
            all_cls_scores,
            all_bbox_preds,
            batch_img_metas=batch_img_metas,
            batch_token_positive_maps=None,
            rescale=rescale,
            use_decoder_layer=use_decoder_layer)
        return predictions
