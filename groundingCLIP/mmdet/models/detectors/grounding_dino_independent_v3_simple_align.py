# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingCLIPv3 simple detector with pre-topk alignment hooks."""

from typing import Dict, Tuple

import torch
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList

from .grounding_dino_independent_v3_simple import \
    GroundingDINOIndependentV3Simple


@MODELS.register_module()
class GroundingDINOIndependentV3SimpleAlign(
        GroundingDINOIndependentV3Simple):
    """V3 simple detector variant for encoder pre-topk alignment loss."""

    def __init__(self,
                 *args,
                 align_loss_weight: float = 1.0,
                 align_iou_threshold: float = 0.5,
                 align_max_pos_per_gt: int = 0,
                 **kwargs) -> None:
        self.align_loss_weight = align_loss_weight
        self.align_iou_threshold = align_iou_threshold
        self.align_max_pos_per_gt = align_max_pos_per_gt
        super().__init__(*args, **kwargs)

    def pre_decoder(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        spatial_shapes: Tensor,
        memory_text: Tensor,
        memory_text_raw: Tensor,
        text_token_mask: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict, Dict]:
        """Select top-k proposals and expose pre-topk tensors to the head."""
        bs = memory.shape[0]
        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)

        if self.use_raw_clip_topk:
            enc_outputs_class = self._raw_clip_similarity(output_memory,
                                                          memory_text_raw)
        else:
            enc_outputs_class = self.encoder_cls_embed(
                output_memory, memory_text, text_token_mask)
        cls_out_features = enc_outputs_class.shape[-1]

        enc_outputs_coord_unact = self.bbox_head.reg_branches[
            self.decoder.num_layers](output_memory) + output_proposals

        topk_indices = torch.topk(
            enc_outputs_class.max(-1)[0], k=self.num_queries, dim=1)[1]
        topk_score = torch.gather(
            enc_outputs_class, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        topk_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        topk_coords = topk_coords_unact.sigmoid()
        topk_coords_unact = topk_coords_unact.detach()

        query = self.query_embedding.weight[:, None, :]
        query = query.repeat(1, bs, 1).transpose(0, 1)
        if self.training:
            dn_label_query, dn_bbox_query, dn_mask, dn_meta = \
                self.dn_query_generator(batch_data_samples)
            query = torch.cat([dn_label_query, query], dim=1)
            reference_points = torch.cat([dn_bbox_query, topk_coords_unact],
                                         dim=1)
        else:
            reference_points = topk_coords_unact
            dn_mask, dn_meta = None, None

        reference_points = reference_points.sigmoid()

        decoder_inputs_dict = dict(
            query=query,
            memory=memory,
            reference_points=reference_points,
            dn_mask=dn_mask,
            memory_text=memory_text,
            text_attention_mask=~text_token_mask,
        )
        head_inputs_dict = dict(
            enc_outputs_class=topk_score,
            enc_outputs_coord=topk_coords,
            dn_meta=dn_meta) if self.training else dict()
        head_inputs_dict["memory_text"] = memory_text
        head_inputs_dict["text_token_mask"] = text_token_mask

        if self.training:
            valid_mask = enc_outputs_coord_unact.isfinite().all(dim=-1)
            # Compute alignment scores from detached output_memory so
            # gradients only reach visual_proj_cls / logit_scale_enc,
            # not memory_trans_fc / encoder / backbone.
            if self.use_raw_clip_topk:
                align_scores = self._raw_clip_similarity(
                    output_memory.detach(), memory_text_raw)
            else:
                align_scores = self.encoder_cls_embed(
                    output_memory.detach(), memory_text, text_token_mask)
            head_inputs_dict["pre_topk_data"] = dict(
                all_enc_scores=align_scores,
                enc_outputs_coord=enc_outputs_coord_unact.sigmoid(),
                valid_mask=valid_mask,
                text_token_mask=text_token_mask,
                align_loss_weight=self.align_loss_weight,
                align_iou_threshold=self.align_iou_threshold,
                align_max_pos_per_gt=self.align_max_pos_per_gt,
            )

        return decoder_inputs_dict, head_inputs_dict
