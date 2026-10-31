# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingCLIPv3 simple detector with configurable raw CLIP text paths."""

import math
from copy import deepcopy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList
from ..layers import SinePositionalEncoding
from ..layers.transformer import (GroundingDinoTransformerDecoder,
                                  GroundingDinoTransformerDecoderV3Simple,
                                  GroundingDinoTransformerEncoderV3Simple)
from ..dense_heads.sentence_level_contrastive import (
    SentenceLevelContrastiveEmbed)
from .grounding_dino_independent_no_text_self_attention_no_text_update import (
    GroundingDINOIndependentNoTextSelfAttentionNoTextUpdate)


@MODELS.register_module()
class GroundingDINOIndependentV3Simple(
        GroundingDINOIndependentNoTextSelfAttentionNoTextUpdate):
    """Raw-CLIP detector with optional encoder text-to-image fusion."""

    def __init__(self,
                 *args,
                 clip_dim: int = 768,
                 use_raw_clip_topk: bool = True,
                 use_raw_clip_decoder_text: bool = True,
                 use_raw_clip_encoder_fusion: bool = False,
                 encoder_raw_clip_fusion_mode: str = "shared",
                 encoder_raw_clip_fusion_cfg: Optional[Dict] = None,
                 **kwargs) -> None:
        self.clip_dim = clip_dim
        self.use_raw_clip_topk = use_raw_clip_topk
        self.use_raw_clip_decoder_text = use_raw_clip_decoder_text
        self.use_raw_clip_encoder_fusion = use_raw_clip_encoder_fusion
        self.encoder_raw_clip_fusion_mode = encoder_raw_clip_fusion_mode
        self.encoder_raw_clip_fusion_cfg = deepcopy(
            encoder_raw_clip_fusion_cfg or {})
        super().__init__(*args, **kwargs)
        self._share_raw_clip_modules()

    def _init_layers(self) -> None:
        """Initialize encoder fusion and raw-CLIP decoder modules."""
        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)
        self.encoder = GroundingDinoTransformerEncoderV3Simple(
            clip_dim=self.clip_dim,
            use_text_to_image_fusion=self.use_raw_clip_encoder_fusion,
            raw_clip_fusion_mode=self.encoder_raw_clip_fusion_mode,
            cross_attn_text_cfg=self.encoder_raw_clip_fusion_cfg,
            **self.encoder)
        if self.use_raw_clip_decoder_text:
            self.decoder = GroundingDinoTransformerDecoderV3Simple(
                clip_dim=self.clip_dim, **self.decoder)
        else:
            self.decoder = GroundingDinoTransformerDecoder(**self.decoder)
        self.embed_dims = self.encoder.embed_dims
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        num_feats = self.positional_encoding.num_feats
        assert num_feats * 2 == self.embed_dims, (
            "embed_dims should be exactly 2 times of num_feats. "
            f"Found {self.embed_dims} and {num_feats}.")

        self.level_embed = nn.Parameter(
            Tensor(self.num_feature_levels, self.embed_dims))
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)

        self.language_model = MODELS.build(self.language_model_cfg)
        self.text_feat_map = nn.Linear(
            self.language_model.language_backbone.body.language_dim,
            self.embed_dims,
            bias=True)
        self.visual_proj_cls = nn.Linear(
            self.embed_dims, self.clip_dim, bias=False)
        self.logit_scale_enc = nn.Parameter(
            torch.tensor(math.log(1 / 0.07), dtype=torch.float32))
        self.encoder_cls_embed = SentenceLevelContrastiveEmbed(
            log_scale="auto", bias=True)

    def init_weights(self) -> None:
        """Initialize transformer weights and the shared CLIP projector."""
        super().init_weights()
        nn.init.xavier_uniform_(self.visual_proj_cls.weight)

    def _share_raw_clip_modules(self) -> None:
        """Wire the detector-owned CLIP classifier into the bbox head."""
        if hasattr(self.bbox_head, "set_shared_classifier"):
            self.bbox_head.set_shared_classifier(self.visual_proj_cls)

    def forward_encoder(self, feat: Tensor, feat_mask: Tensor,
                        feat_pos: Tensor, spatial_shapes: Tensor,
                        level_start_index: Tensor, valid_ratios: Tensor,
                        text_dict: Dict) -> Dict:
        """Forward encoder fusion while keeping decoder text untouched."""
        raw_memory_text = text_dict.get("embedded_raw", text_dict["embedded"])
        memory_text = text_dict["embedded"]
        text_token_mask = text_dict.get("masks")

        batch_size = feat.size(0)
        if memory_text.dim() == 2:
            num_classes, embed_dims = memory_text.shape
            memory_text = memory_text.unsqueeze(0).expand(
                batch_size, num_classes, embed_dims)
        if raw_memory_text.dim() == 2:
            num_classes, embed_dims = raw_memory_text.shape
            raw_memory_text = raw_memory_text.unsqueeze(0).expand(
                batch_size, num_classes, embed_dims)

        if text_token_mask is not None and text_token_mask.dim() == 1:
            text_token_mask = text_token_mask.unsqueeze(0).expand(
                batch_size, -1)

        memory, memory_text = self.encoder(
            query=feat,
            query_pos=feat_pos,
            key_padding_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            memory_text=memory_text,
            fusion_memory_text=raw_memory_text,
            text_attention_mask=~text_token_mask
            if text_token_mask is not None else None)

        return dict(
            memory=memory,
            memory_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            memory_text=memory_text,
            memory_text_raw=raw_memory_text,
            text_token_mask=text_token_mask)

    def _raw_clip_similarity(self, visual_feat: Tensor,
                             raw_text_feat: Tensor) -> Tensor:
        """Project image features to CLIP space and score against raw text."""
        visual_cls = F.normalize(self.visual_proj_cls(visual_feat), dim=-1)
        text_cls = F.normalize(raw_text_feat, dim=-1)
        if text_cls.dim() == 2:
            text_cls = text_cls.unsqueeze(0).expand(visual_cls.size(0), -1, -1)
        logits = torch.bmm(visual_cls, text_cls.transpose(-1, -2))
        return logits * self.logit_scale_enc.exp()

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
        """Select top-k proposals using raw CLIP text instead of text_feat_map."""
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
        return decoder_inputs_dict, head_inputs_dict

    def _prepare_text_dict(self, raw_text_dict: Dict) -> Dict:
        """Prepare raw and mapped text features for v3 ablations."""
        raw_text = raw_text_dict["embedded"]
        if raw_text.dim() == 2:
            mapped_text = self.text_feat_map(raw_text)
        else:
            batch_size, num_classes, embed_dim = raw_text.shape
            mapped_text = self.text_feat_map(raw_text.view(-1, embed_dim))
            mapped_text = mapped_text.view(batch_size, num_classes, -1)

        text_dict = dict(raw_text_dict)
        text_dict["embedded_raw"] = raw_text
        text_dict["embedded_mapped"] = mapped_text
        text_dict["embedded"] = (
            raw_text if self.use_raw_clip_decoder_text else mapped_text)
        return text_dict

    def forward_transformer(
        self,
        img_feats: Tuple[Tensor],
        text_dict: Dict,
        batch_data_samples: OptSampleList = None,
    ) -> Dict:
        """Forward transformer and keep raw text for top-k and cls heads."""
        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(
            img_feats, batch_data_samples)
        encoder_outputs_dict = self.forward_encoder(
            **encoder_inputs_dict, text_dict=text_dict)
        tmp_dec_in, head_inputs_dict = self.pre_decoder(
            **encoder_outputs_dict, batch_data_samples=batch_data_samples)
        decoder_inputs_dict.update(tmp_dec_in)
        decoder_outputs_dict = self.forward_decoder(**decoder_inputs_dict)
        head_inputs_dict.update(decoder_outputs_dict)
        head_inputs_dict["memory_text"] = encoder_outputs_dict["memory_text_raw"]
        head_inputs_dict["text_token_mask"] = encoder_outputs_dict[
            "text_token_mask"]
        return head_inputs_dict

    def _loss_with_shared_texts(self, batch_inputs: Tensor,
                                batch_data_samples: OptSampleList) -> dict:
        """Loss computation with shared raw/mapped text paths."""
        text_prompts = batch_data_samples[0].text
        class_names = self._parse_class_names(text_prompts)
        num_classes = len(class_names)

        text_dict = self.language_model(class_names)
        text_dict = self._prepare_text_dict(text_dict)

        visual_feats = self.extract_feat(batch_inputs)
        head_inputs_dict = self.forward_transformer(
            visual_feats, text_dict, batch_data_samples)

        head_inputs_dict["num_classes"] = num_classes

        for data_sample in batch_data_samples:
            num_instances = len(data_sample.gt_instances)
            device = text_dict["embedded_raw"].device
            data_sample.gt_instances.text_token_mask = torch.ones(
                num_instances, num_classes, dtype=torch.bool, device=device)
            positive_maps = torch.zeros(
                num_instances, num_classes, dtype=torch.float32, device=device)
            for index, label in enumerate(data_sample.gt_instances.labels):
                positive_maps[index, label] = 1.0
            data_sample.gt_instances.positive_maps = positive_maps

        return self.bbox_head.loss(
            **head_inputs_dict, batch_data_samples=batch_data_samples)

    def _loss_with_batch_texts(self, batch_inputs: Tensor,
                               batch_data_samples: OptSampleList) -> dict:
        """Loss computation with per-image text and dual text paths."""
        batch_texts = [sample.texts for sample in batch_data_samples]
        text_dict = self.language_model.forward_batch(batch_texts)
        text_dict = self._prepare_text_dict(text_dict)
        num_classes = text_dict["embedded_raw"].shape[1]

        visual_feats = self.extract_feat(batch_inputs)
        head_inputs_dict = self.forward_transformer(
            visual_feats, text_dict, batch_data_samples)
        head_inputs_dict["num_classes"] = num_classes

        for image_index, data_sample in enumerate(batch_data_samples):
            num_instances = len(data_sample.gt_instances)
            device = text_dict["embedded_raw"].device
            image_mask = text_dict["masks"][image_index]
            data_sample.gt_instances.text_token_mask = image_mask.unsqueeze(
                0).expand(num_instances, -1).clone()

            positive_maps = torch.zeros(
                num_instances, num_classes, dtype=torch.float32, device=device)
            for instance_index, label in enumerate(data_sample.gt_instances.labels):
                label_index = int(label)
                if label_index < num_classes:
                    positive_maps[instance_index, label_index] = 1.0
            data_sample.gt_instances.positive_maps = positive_maps

        return self.bbox_head.loss(
            **head_inputs_dict, batch_data_samples=batch_data_samples)

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: OptSampleList,
                rescale: bool = True) -> OptSampleList:
        """Predict with dual text paths while exposing raw CLIP to the head."""
        text_prompts = batch_data_samples[0].text
        class_names = self._parse_class_names(text_prompts)
        num_classes = len(class_names)

        text_dict = self.language_model(class_names)
        text_dict = self._prepare_text_dict(text_dict)

        visual_feats = self.extract_feat(batch_inputs)
        head_inputs_dict = self.forward_transformer(
            visual_feats, text_dict, batch_data_samples)
        head_inputs_dict["num_classes"] = num_classes

        results_list = self.bbox_head.predict(
            **head_inputs_dict,
            rescale=rescale,
            batch_data_samples=batch_data_samples)

        for data_sample in batch_data_samples:
            data_sample.set_metainfo({"class_names": class_names})

        return self.add_pred_to_datasample(batch_data_samples, results_list)
