# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingDINOIndependentV2: CLIP-style contrastive classification detector.

This detector uses CLIP-style contrastive classification that:
1. Projects visual features to CLIP embedding space (256→512)
2. Uses raw CLIP text embeddings (512-d) without projection for classification
3. Preserves a separate projection (512→256) for encoder cross-attention

Key architectural change from v1:
- v1: text_feat_map projects CLIP→visual space, classification in 256-d
- v2: text_encoder_proj for encoder, visual_projection for classification in 512-d
"""
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList
from .grounding_dino_independent import GroundingDINOIndependent


@MODELS.register_module()
class GroundingDINOIndependentV2(GroundingDINOIndependent):
    """GroundingDINO with CLIP-style contrastive classification.

    This detector extends GroundingDINOIndependent with:
    - Separate text_encoder_proj (512→256) for encoder cross-attention
    - Raw CLIP embeddings (512-d) passed to head for classification
    - CLIPStyleContrastiveEmbed in head projects visual→CLIP space

    The key insight is that classification should happen in CLIP's pretrained
    embedding space to preserve semantic structure for novel classes.

    Args:
        language_model (dict): Language model config (CLIPTextModelIndependent).
        bbox_head (dict): Bbox head config (GroundingDINOHeadIndependentV2).
        clip_dim (int): CLIP embedding dimension. Defaults to 512.

    Example:
        >>> model = dict(
        ...     type='GroundingDINOIndependentV2',
        ...     language_model=dict(
        ...         type='CLIPTextModelIndependent',
        ...         name='openai/clip-vit-base-patch32',
        ...         freeze=True),
        ...     bbox_head=dict(
        ...         type='GroundingDINOHeadIndependentV2',
        ...         contrastive_cfg=dict(visual_dim=256, clip_dim=512)))
    """

    def __init__(self, *args, clip_dim: int = 512, **kwargs) -> None:
        self.clip_dim = clip_dim
        super().__init__(*args, **kwargs)

    def _init_layers(self) -> None:
        """Initialize layers.

        Key change: Replace text_feat_map with text_encoder_proj.
        - text_encoder_proj: 512→256 for encoder cross-attention only
        - Classification uses raw 512-d CLIP embeddings
        """
        super()._init_layers()

        # Get CLIP dimension from language model
        clip_hidden_dim = self.language_model.language_backbone.body.language_dim

        # For encoder cross-attention: CLIP (512) → visual space (256)
        # This is similar to old text_feat_map but only used for encoder
        self.text_encoder_proj = nn.Linear(
            clip_hidden_dim,
            self.embed_dims,
            bias=True)

        # Initialize
        nn.init.constant_(self.text_encoder_proj.bias.data, 0)
        nn.init.xavier_uniform_(self.text_encoder_proj.weight.data)

        # For encoder-stage classification (pre_decoder), use 256-d embeddings
        # This is a simple dot-product classifier like the original
        from mmdet.models.dense_heads.sentence_level_contrastive import SentenceLevelContrastiveEmbed
        self.encoder_cls_embed = SentenceLevelContrastiveEmbed(
            log_scale='auto',
            bias=True)

        # Note: text_feat_map from parent is still created but we don't use it
        # for classification. We override loss/predict to use raw CLIP embeddings.

    def pre_decoder(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        spatial_shapes: Tensor,
        memory_text: Tensor,
        text_token_mask: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict, Dict]:
        """Pre-process decoder inputs with encoder-specific classification.

        Override parent's pre_decoder to use 256-d encoder_cls_embed for
        encoder-stage classification, since the head's CLIPStyleContrastiveEmbed
        expects 512-d CLIP embeddings.
        """
        bs = memory.shape[0]

        # Generate encoder output proposals
        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)

        # Use encoder_cls_embed (256-d) instead of head's cls_branches
        # memory_text is already projected to 256-d at this point
        enc_outputs_class = self.encoder_cls_embed(
            output_memory, memory_text, text_token_mask)

        cls_out_features = enc_outputs_class.shape[-1]

        enc_outputs_coord_unact = self.bbox_head.reg_branches[
            self.decoder.num_layers](output_memory) + output_proposals

        # Select top-k proposals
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

        # Prepare query embeddings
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

        head_inputs_dict['memory_text'] = memory_text
        head_inputs_dict['text_token_mask'] = text_token_mask

        return decoder_inputs_dict, head_inputs_dict

    def _loss_with_shared_texts(self, batch_inputs: Tensor,
                                batch_data_samples: OptSampleList) -> dict:
        """Loss computation with shared text mode.

        Key change: Pass both projected (for encoder) and raw (for head)
        CLIP embeddings.
        """
        # 1. Parse class names
        text_prompts = batch_data_samples[0].text
        class_names = self._parse_class_names(text_prompts)
        num_classes = len(class_names)

        # 2. Get CLIP embeddings
        text_dict = self.language_model(class_names)
        # text_dict['embedded']: [C, 512] - raw CLIP embeddings

        # 3. Store raw CLIP embeddings for head classification
        raw_clip_embeddings = text_dict['embedded'].clone()  # [C, 512]

        # 4. Project for encoder cross-attention
        text_dict['embedded'] = self.text_encoder_proj(text_dict['embedded'])
        # Now: [C, 256] for encoder

        # 5. Extract visual features
        visual_feats = self.extract_feat(batch_inputs)

        # 6. Forward through transformer
        head_inputs_dict = self.forward_transformer(
            visual_feats, text_dict, batch_data_samples)

        # 7. IMPORTANT: Replace memory_text with raw CLIP embeddings for head
        # The head's CLIPStyleContrastiveEmbed expects 512-d embeddings
        head_inputs_dict['memory_text'] = raw_clip_embeddings  # [C, 512]

        # 8. Set text_token_mask and num_classes
        if 'text_token_mask' not in head_inputs_dict or head_inputs_dict['text_token_mask'] is None:
            head_inputs_dict['text_token_mask'] = text_dict['masks']
        head_inputs_dict['num_classes'] = num_classes

        # 9. Add text_token_mask and positive_maps to gt_instances
        for data_sample in batch_data_samples:
            num_instances = len(data_sample.gt_instances)
            device = raw_clip_embeddings.device

            data_sample.gt_instances.text_token_mask = torch.ones(
                num_instances, num_classes, dtype=torch.bool, device=device)

            positive_maps = torch.zeros(
                num_instances, num_classes, dtype=torch.float32, device=device)
            for i, label in enumerate(data_sample.gt_instances.labels):
                positive_maps[i, label] = 1.0
            data_sample.gt_instances.positive_maps = positive_maps

        losses = self.bbox_head.loss(
            **head_inputs_dict,
            batch_data_samples=batch_data_samples)

        return losses

    def _loss_with_batch_texts(self, batch_inputs: Tensor,
                               batch_data_samples: OptSampleList) -> dict:
        """Loss computation with per-image text mode."""
        # 1. Collect per-image texts
        batch_texts = []
        for sample in batch_data_samples:
            batch_texts.append(sample.texts)

        # 2. Batch text encoding
        text_dict = self.language_model.forward_batch(batch_texts)
        # text_dict['embedded']: [B, C, 512]
        # text_dict['masks']: [B, C]

        # 3. Store raw CLIP embeddings for head
        raw_clip_embeddings = text_dict['embedded'].clone()  # [B, C, 512]

        # 4. Project for encoder
        B, C, D = text_dict['embedded'].shape
        embedded = text_dict['embedded'].view(B * C, D)
        embedded = self.text_encoder_proj(embedded)
        text_dict['embedded'] = embedded.view(B, C, -1)  # [B, C, 256]

        num_classes = C

        # 5. Extract visual features
        visual_feats = self.extract_feat(batch_inputs)

        # 6. Forward through transformer
        head_inputs_dict = self.forward_transformer(
            visual_feats, text_dict, batch_data_samples)

        # 7. Replace memory_text with raw CLIP embeddings
        head_inputs_dict['memory_text'] = raw_clip_embeddings  # [B, C, 512]

        # 8. Set text_token_mask and num_classes
        if 'text_token_mask' not in head_inputs_dict or head_inputs_dict['text_token_mask'] is None:
            head_inputs_dict['text_token_mask'] = text_dict['masks']
        head_inputs_dict['num_classes'] = num_classes

        # 9. Add per-image text_token_mask and positive_maps
        for i, data_sample in enumerate(batch_data_samples):
            num_instances = len(data_sample.gt_instances)
            device = raw_clip_embeddings.device

            image_mask = text_dict['masks'][i]
            data_sample.gt_instances.text_token_mask = image_mask.unsqueeze(0).expand(
                num_instances, -1).clone()

            positive_maps = torch.zeros(
                num_instances, num_classes, dtype=torch.float32, device=device)
            for j, label in enumerate(data_sample.gt_instances.labels):
                label_idx = int(label)
                if label_idx < num_classes:
                    positive_maps[j, label_idx] = 1.0
            data_sample.gt_instances.positive_maps = positive_maps

        losses = self.bbox_head.loss(
            **head_inputs_dict,
            batch_data_samples=batch_data_samples)

        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: OptSampleList,
                rescale: bool = True) -> OptSampleList:
        """Predict with CLIP-style classification."""
        # 1. Parse class names
        text_prompts = batch_data_samples[0].text
        class_names = self._parse_class_names(text_prompts)
        num_classes = len(class_names)

        # 2. Get CLIP embeddings
        text_dict = self.language_model(class_names)

        # 3. Store raw CLIP embeddings for head
        raw_clip_embeddings = text_dict['embedded'].clone()  # [C, 512]

        # 4. Project for encoder
        text_dict['embedded'] = self.text_encoder_proj(text_dict['embedded'])

        # 5. Extract visual features
        visual_feats = self.extract_feat(batch_inputs)

        # 6. Forward through transformer
        head_inputs_dict = self.forward_transformer(
            visual_feats, text_dict, batch_data_samples)

        # 7. Replace memory_text with raw CLIP embeddings for head
        head_inputs_dict['memory_text'] = raw_clip_embeddings  # [C, 512]
        head_inputs_dict['num_classes'] = num_classes

        # 8. Head prediction
        results_list = self.bbox_head.predict(
            **head_inputs_dict,
            rescale=rescale,
            batch_data_samples=batch_data_samples)

        # 9. Post-process
        for data_sample in batch_data_samples:
            data_sample.set_metainfo({'class_names': class_names})

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)

        return batch_data_samples
