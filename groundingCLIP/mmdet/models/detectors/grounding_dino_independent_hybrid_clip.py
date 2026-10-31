# Copyright (c) OpenMMLab. All rights reserved.
"""Hybrid GroundingCLIP: raw CLIP encoder top-k + fusion decoder."""

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList
from .grounding_dino_independent_no_text_self_attention import (
    GroundingDINOIndependentNoTextSelfAttention)


@MODELS.register_module()
class GroundingDINOIndependentHybridCLIP(
        GroundingDINOIndependentNoTextSelfAttention):
    """Hybrid detector combining raw CLIP encoder scoring with fusion decoder.

    Inherits from NoTextSelfAttention (fusion encoder + standard 256d decoder)
    and adds raw CLIP similarity scoring for encoder top-k proposal selection.

    Architecture:
        - Encoder fusion: BiMultiHeadAttention on 256d mapped text (inherited)
        - Encoder top-k: raw CLIP cosine similarity in 768d space (added)
        - Decoder: standard cross-attention on 256d grounded text (inherited)
        - Head: SentenceLevelContrastiveEmbed on 256d grounded text (inherited)
    """

    def __init__(self, *args, clip_dim: int = 768, **kwargs) -> None:
        self.clip_dim = clip_dim
        self.use_raw_clip_topk = True
        self.use_raw_clip_decoder_text = False
        super().__init__(*args, **kwargs)

    def _init_layers(self) -> None:
        """Initialize layers with additional raw CLIP scoring modules."""
        super()._init_layers()
        # Raw CLIP scoring for encoder top-k (from v3_simple)
        self.visual_proj_cls = nn.Linear(
            self.embed_dims, self.clip_dim, bias=False)
        self.logit_scale_enc = nn.Parameter(
            torch.tensor(math.log(1 / 0.07), dtype=torch.float32))

    def init_weights(self) -> None:
        """Initialize weights including the CLIP projector."""
        super().init_weights()
        nn.init.xavier_uniform_(self.visual_proj_cls.weight)

    def _raw_clip_similarity(self, visual_feat: Tensor,
                             raw_text_feat: Tensor) -> Tensor:
        """Project image features to CLIP space and score against raw text."""
        visual_cls = F.normalize(self.visual_proj_cls(visual_feat), dim=-1)
        text_cls = F.normalize(raw_text_feat, dim=-1)
        if text_cls.dim() == 2:
            text_cls = text_cls.unsqueeze(0).expand(visual_cls.size(0), -1, -1)
        logits = torch.bmm(visual_cls, text_cls.transpose(-1, -2))
        return logits * self.logit_scale_enc.exp()

    def _prepare_text_dict(self, raw_text_dict: Dict) -> Dict:
        """Create dual text paths: raw 768d for top-k, mapped 256d for rest."""
        raw_text = raw_text_dict['embedded']
        if raw_text.dim() == 2:
            mapped_text = self.text_feat_map(raw_text)
        else:
            B, C, D = raw_text.shape
            mapped_text = self.text_feat_map(raw_text.view(-1, D))
            mapped_text = mapped_text.view(B, C, -1)

        text_dict = dict(raw_text_dict)
        text_dict['embedded_raw'] = raw_text
        text_dict['embedded_mapped'] = mapped_text
        text_dict['embedded'] = mapped_text
        return text_dict

    def forward_encoder(self, feat: Tensor, feat_mask: Tensor,
                        feat_pos: Tensor, spatial_shapes: Tensor,
                        level_start_index: Tensor, valid_ratios: Tensor,
                        text_dict: Dict) -> Dict:
        """Forward encoder, preserving raw CLIP text for top-k scoring."""
        # Extract raw text before encoder fusion
        raw_memory_text = text_dict.get('embedded_raw', text_dict['embedded'])

        # Batch-expand raw text if needed
        B = feat.size(0)
        if raw_memory_text.dim() == 2:
            C, D = raw_memory_text.shape
            raw_memory_text = raw_memory_text.unsqueeze(0).expand(B, C, D)

        # Run parent encoder (NoTextSelfAttention: fusion on 256d mapped text)
        result = super().forward_encoder(
            feat, feat_mask, feat_pos, spatial_shapes,
            level_start_index, valid_ratios, text_dict)

        # Add raw text for pre_decoder top-k scoring
        result['memory_text_raw'] = raw_memory_text
        return result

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
        """Select top-k proposals using raw CLIP scoring in 768d space.

        Uses _raw_clip_similarity for encoder top-k selection while keeping
        decoder and head on grounded 256d memory_text.
        """
        bs = memory.shape[0]

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)

        # Raw CLIP scoring instead of cls_branches
        enc_outputs_class = self._raw_clip_similarity(
            output_memory, memory_text_raw)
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

        # Decoder uses grounded 256d memory_text (not raw)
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

        # Head also uses grounded 256d memory_text
        head_inputs_dict['memory_text'] = memory_text
        head_inputs_dict['text_token_mask'] = text_token_mask
        return decoder_inputs_dict, head_inputs_dict

    def forward_transformer(
        self,
        img_feats: Tuple[Tensor],
        text_dict: Dict,
        batch_data_samples: OptSampleList = None,
    ) -> Dict:
        """Forward transformer with raw CLIP top-k and grounded decoder."""
        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(
            img_feats, batch_data_samples)
        encoder_outputs_dict = self.forward_encoder(
            **encoder_inputs_dict, text_dict=text_dict)
        tmp_dec_in, head_inputs_dict = self.pre_decoder(
            **encoder_outputs_dict, batch_data_samples=batch_data_samples)
        decoder_inputs_dict.update(tmp_dec_in)
        decoder_outputs_dict = self.forward_decoder(**decoder_inputs_dict)
        head_inputs_dict.update(decoder_outputs_dict)
        # Keep grounded 256d text for head (do NOT overwrite with raw)
        return head_inputs_dict

    def _loss_with_shared_texts(self, batch_inputs: Tensor,
                                batch_data_samples: OptSampleList) -> dict:
        """Loss computation with dual text paths (shared text mode)."""
        text_prompts = batch_data_samples[0].text
        class_names = self._parse_class_names(text_prompts)
        num_classes = len(class_names)

        text_dict = self.language_model(class_names)
        text_dict = self._prepare_text_dict(text_dict)

        visual_feats = self.extract_feat(batch_inputs)
        head_inputs_dict = self.forward_transformer(
            visual_feats, text_dict, batch_data_samples)
        head_inputs_dict['num_classes'] = num_classes

        for data_sample in batch_data_samples:
            num_instances = len(data_sample.gt_instances)
            device = text_dict['embedded'].device
            data_sample.gt_instances.text_token_mask = torch.ones(
                num_instances, num_classes, dtype=torch.bool, device=device)
            positive_maps = torch.zeros(
                num_instances, num_classes, dtype=torch.float32, device=device)
            for i, label in enumerate(data_sample.gt_instances.labels):
                positive_maps[i, label] = 1.0
            data_sample.gt_instances.positive_maps = positive_maps

        return self.bbox_head.loss(
            **head_inputs_dict, batch_data_samples=batch_data_samples)

    def _loss_with_batch_texts(self, batch_inputs: Tensor,
                               batch_data_samples: OptSampleList) -> dict:
        """Loss computation with dual text paths (per-image text mode)."""
        batch_texts = [sample.texts for sample in batch_data_samples]
        text_dict = self.language_model.forward_batch(batch_texts)
        text_dict = self._prepare_text_dict(text_dict)
        num_classes = text_dict['embedded'].shape[1]

        visual_feats = self.extract_feat(batch_inputs)
        head_inputs_dict = self.forward_transformer(
            visual_feats, text_dict, batch_data_samples)
        head_inputs_dict['num_classes'] = num_classes

        for i, data_sample in enumerate(batch_data_samples):
            num_instances = len(data_sample.gt_instances)
            device = text_dict['embedded'].device
            image_mask = text_dict['masks'][i]
            data_sample.gt_instances.text_token_mask = image_mask.unsqueeze(
                0).expand(num_instances, -1).clone()
            positive_maps = torch.zeros(
                num_instances, num_classes, dtype=torch.float32, device=device)
            for j, label in enumerate(data_sample.gt_instances.labels):
                label_idx = int(label)
                if label_idx < num_classes:
                    positive_maps[j, label_idx] = 1.0
            data_sample.gt_instances.positive_maps = positive_maps

        return self.bbox_head.loss(
            **head_inputs_dict, batch_data_samples=batch_data_samples)

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: OptSampleList,
                rescale: bool = True) -> OptSampleList:
        """Predict with dual text paths."""
        text_prompts = batch_data_samples[0].text
        class_names = self._parse_class_names(text_prompts)
        num_classes = len(class_names)

        text_dict = self.language_model(class_names)
        text_dict = self._prepare_text_dict(text_dict)

        visual_feats = self.extract_feat(batch_inputs)
        head_inputs_dict = self.forward_transformer(
            visual_feats, text_dict, batch_data_samples)
        head_inputs_dict['num_classes'] = num_classes

        results_list = self.bbox_head.predict(
            **head_inputs_dict,
            rescale=rescale,
            use_decoder_layer=self._get_use_decoder_layer(),
            batch_data_samples=batch_data_samples)

        for data_sample in batch_data_samples:
            data_sample.set_metainfo({'class_names': class_names})

        return self.add_pred_to_datasample(batch_data_samples, results_list)
