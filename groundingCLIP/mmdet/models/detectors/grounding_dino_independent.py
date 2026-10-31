# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor
import torch.nn as nn

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList
from .grounding_dino import GroundingDINO


@MODELS.register_module()
class GroundingDINOIndependent(GroundingDINO):
    """GroundingDINO with independent class processing.

    This detector processes each class name independently through CLIP text
    encoder to extract EOT (end-of-text) embeddings, then uses sentence-level
    fusion and classification.

    Key differences from GroundingDINO:
    - Each class processed independently (no concatenation)
    - Uses sentence-level embeddings (EOT) instead of all tokens
    - Direct class-level classification without positive_map
    - Solves token length limitation (supports 1000+ classes)

    Args:
        language_model (dict): Language model config. Should use
            CLIPTextModelIndependent for independent processing.
        bbox_head (dict): Bbox head config. Should use
            GroundingDINOHeadIndependent for sentence-level classification.
        use_autocast (bool): Whether to use automatic mixed precision.
            Defaults to False.

    Example:
        >>> model = dict(
        ...     type='GroundingDINOIndependent',
        ...     language_model=dict(
        ...         type='CLIPTextModelIndependent',
        ...         name='openai/clip-vit-base-patch32',
        ...         prompt_template='a photo of a {}'),
        ...     bbox_head=dict(
        ...         type='GroundingDINOHeadIndependent',
        ...         contrastive_cfg=dict(log_scale='auto', bias=True)))
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # Replace text_feat_map with nn.Identity() when input/output dims
        # match.  This preserves the pretrained CLIP embedding geometry
        # instead of corrupting it with a randomly-initialised projection.
        language_dim = self.language_model.language_backbone.body.language_dim
        if language_dim == self.embed_dims:
            self.text_feat_map = nn.Identity()

    def init_weights(self) -> None:
        """Initialize weights, skipping text_feat_map when it is Identity."""
        if isinstance(self.text_feat_map, nn.Identity):
            # text_feat_map is Identity — skip the Linear-specific weight
            # init in GroundingDINO.init_weights() and call DINO directly.
            from mmdet.models.detectors.dino import DINO
            DINO.init_weights(self)
        else:
            super().init_weights()

    def _parse_class_names(self, text_prompts):
        """Parse class names from text prompts.

        Args:
            text_prompts (str or list): Text prompts.
                - str: "person . car . bicycle ." (concatenated)
                - list: ["person", "car", "bicycle"] (already parsed)

        Returns:
            list: List of class names.

        Example:
            >>> detector = GroundingDINOIndependent(...)
            >>> detector._parse_class_names("person . car . bicycle .")
            ['person', 'car', 'bicycle']
            >>> detector._parse_class_names(["person", "car", "bicycle"])
            ['person', 'car', 'bicycle']
        """
        if isinstance(text_prompts, str):
            # Remove trailing separator and split
            text_prompts = text_prompts.rstrip(self._special_tokens).rstrip()
            return [c.strip() for c in text_prompts.split(self._special_tokens)]
        elif isinstance(text_prompts, (list, tuple)):
            return list(text_prompts)
        else:
            raise TypeError(f'Unsupported text_prompts type: {type(text_prompts)}')

    def _get_use_decoder_layer(self) -> Optional[int]:
        """Return the configured decoder layer for inference, if any."""
        test_cfg = getattr(self, 'test_cfg', None)
        if test_cfg is None:
            return None
        if isinstance(test_cfg, dict):
            return test_cfg.get('use_decoder_layer')
        return getattr(test_cfg, 'use_decoder_layer', None)

    def forward_encoder(self, feat: Tensor, feat_mask: Tensor,
                        feat_pos: Tensor, spatial_shapes: Tensor,
                        level_start_index: Tensor, valid_ratios: Tensor,
                        text_dict: Dict) -> Dict:
        """Forward encoder with sentence-level text embeddings.

        Args:
            feat: Visual features.
            feat_mask: Visual feature mask.
            feat_pos: Visual feature positional encoding.
            spatial_shapes: Spatial shapes of features.
            level_start_index: Start index of each level.
            valid_ratios: Valid ratios.
            text_dict: Text dictionary containing:
                - 'embedded': [num_classes, embed_dim] sentence embeddings
                - 'masks': [num_classes] all True (no padding)
                - 'eot_embeddings': [num_classes, embed_dim] (same as embedded)
                - 'num_classes': int

        Returns:
            Dict: Encoder outputs containing memory, memory_text, etc.
        """
        # Get sentence-level embeddings
        # text_dict['embedded']: [C, D] where C = num_classes
        memory_text_input = text_dict['embedded']  # [C, D]
        text_token_mask = text_dict.get('masks')  # [C]

        # Expand to batch dimension if needed
        # Encoder expects [B, L, D] format
        B = feat.size(0)
        if memory_text_input.dim() == 2:
            C, D = memory_text_input.shape
            memory_text_input = memory_text_input.unsqueeze(0).expand(B, C, D)
            # memory_text_input: [B, C, D]

        if text_token_mask is not None and text_token_mask.dim() == 1:
            text_token_mask = text_token_mask.unsqueeze(0).expand(B, -1)
            # text_token_mask: [B, C]

        # Create text self-attention masks (all True for sentence-level)
        # IMPORTANT: Must be [B, C, C] for encoder text_layers which does:
        #   attn_mask=~text_self_attention_masks.repeat(text_num_heads, 1, 1)
        C = memory_text_input.size(1)
        text_self_attention_masks = torch.ones(
            B, C, C, dtype=torch.bool, device=memory_text_input.device)  # [B, C, C]

        # Create position_ids for text (sequential)
        position_ids = torch.arange(
            C, device=memory_text_input.device).unsqueeze(0).expand(B, C)

        # Forward through encoder
        # Note: Existing encoder can handle any sequence length!
        # We just pass [B, C, D] instead of [B, L, D]
        memory, memory_text = self.encoder(
            query=feat,
            query_pos=feat_pos,
            key_padding_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            # Text inputs - sentence level!
            memory_text=memory_text_input,  # [B, C, D]
            text_attention_mask=~text_token_mask if text_token_mask is not None else None,
            position_ids=position_ids,  # [B, C]
            text_self_attention_masks=text_self_attention_masks)  # [B, C, C]

        encoder_outputs_dict = dict(
            memory=memory,
            memory_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            memory_text=memory_text,  # [B, C, D] - sentence embeddings!
            text_token_mask=text_token_mask,
            )
        return encoder_outputs_dict

    def pre_decoder(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        spatial_shapes: Tensor,
        memory_text: Tensor,
        text_token_mask: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict]:
        """Pre-process decoder inputs with sentence-level embeddings.

        Override parent's pre_decoder to handle dynamic num_classes
        instead of fixed max_text_len.

        Args:
            memory: Visual features from encoder [B, HW, D]
            memory_mask: Attention mask for visual features [B, HW]
            spatial_shapes: Spatial shapes of multi-scale features
            memory_text: Sentence-level text embeddings [B, C, D]
            text_token_mask: Mask for text features [B, C]
            batch_data_samples: Batch data samples

        Returns:
            Tuple of decoder inputs dict and head inputs dict
        """
        bs = memory.shape[0]

        # Generate encoder output proposals
        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)

        # Get encoder classification scores
        # For independent processing, num_classes is dynamic (based on C)
        enc_outputs_class = self.bbox_head.cls_branches[
            self.decoder.num_layers](output_memory, memory_text,
                                     text_token_mask)

        # IMPORTANT: For sentence-level processing, cls_out_features = num_classes (C)
        # This is DYNAMIC, not fixed like max_text_len=256 in token-level
        cls_out_features = enc_outputs_class.shape[-1]  # Get actual num_classes from output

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
        # NOTE: text_token_mask is the padding mask for class embeddings [B, C]
        # where True means valid class, False means padding (but we don't have padding)
        head_inputs_dict = dict(
            enc_outputs_class=topk_score,
            enc_outputs_coord=topk_coords,
            dn_meta=dn_meta) if self.training else dict()

        # IMPORTANT: Add memory_text and text_token_mask for both training and inference
        head_inputs_dict['memory_text'] = memory_text
        head_inputs_dict['text_token_mask'] = text_token_mask

        return decoder_inputs_dict, head_inputs_dict

    def _has_per_image_texts(self, batch_data_samples: OptSampleList) -> bool:
        """Check if batch_data_samples have per-image texts.

        Per-image texts are stored as a list of strings in sample.texts,
        which is different from the shared text prompt in sample.text.

        Args:
            batch_data_samples: Batch data samples.

        Returns:
            bool: True if per-image texts are available.
        """
        if len(batch_data_samples) == 0:
            return False
        first_sample = batch_data_samples[0]
        # Check if 'texts' attribute exists and is a list of strings
        if hasattr(first_sample, 'texts'):
            texts = first_sample.texts
            if isinstance(texts, (list, tuple)) and len(texts) > 0:
                # Check if it's a list of strings (per-image texts)
                # vs list of list of strings (class texts with synonyms)
                return isinstance(texts[0], str)
        return False

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: OptSampleList) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        This method supports two modes:
        1. Shared text mode: All images share the same class names (original mode)
           - Uses sample.text which contains class names string
           - Uses language_model.forward() for single encoding
        2. Per-image text mode: Each image has different class texts
           - Uses sample.texts which contains list of class names
           - Uses language_model.forward_batch() for batch encoding
           - Supports mixed training (O365 + GQA/Flickr)

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components.
        """
        # Check if we have per-image texts
        if self._has_per_image_texts(batch_data_samples):
            return self._loss_with_batch_texts(batch_inputs, batch_data_samples)
        else:
            return self._loss_with_shared_texts(batch_inputs, batch_data_samples)

    def _loss_with_shared_texts(self, batch_inputs: Tensor,
                                batch_data_samples: OptSampleList) -> dict:
        """Loss computation with shared text mode (original implementation).

        All images in the batch share the same class names.

        Args:
            batch_inputs: Input images.
            batch_data_samples: Batch data samples with shared text.

        Returns:
            dict: Loss components.
        """
        # 1. Parse class names from batch_data_samples
        text_prompts = batch_data_samples[0].text
        class_names = self._parse_class_names(text_prompts)
        num_classes = len(class_names)

        # 2. Independent processing: extract EOT embeddings
        text_dict = self.language_model(class_names)

        # 3. Project to encoder dimension
        text_dict['embedded'] = self.text_feat_map(text_dict['embedded'])

        # 4. Extract visual features
        visual_feats = self.extract_feat(batch_inputs)

        # 5. Forward through transformer
        head_inputs_dict = self.forward_transformer(
            visual_feats, text_dict, batch_data_samples)

        # 6. Set text_token_mask and num_classes
        if 'text_token_mask' not in head_inputs_dict or head_inputs_dict['text_token_mask'] is None:
            head_inputs_dict['text_token_mask'] = text_dict['masks']
        head_inputs_dict['num_classes'] = num_classes

        # 7. Add text_token_mask and positive_maps to gt_instances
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

        losses = self.bbox_head.loss(
            **head_inputs_dict,
            batch_data_samples=batch_data_samples)

        return losses

    def _loss_with_batch_texts(self, batch_inputs: Tensor,
                               batch_data_samples: OptSampleList) -> dict:
        """Loss computation with per-image text mode.

        Each image has its own set of class texts, enabling mixed training
        on datasets with different class vocabularies (e.g., O365 + GQA/Flickr).

        Args:
            batch_inputs: Input images.
            batch_data_samples: Batch data samples with per-image texts.

        Returns:
            dict: Loss components.
        """
        # 1. Collect per-image texts
        batch_texts = []
        batch_text_masks = []
        for sample in batch_data_samples:
            batch_texts.append(sample.texts)  # List[str]
            if hasattr(sample, 'text_masks'):
                batch_text_masks.append(sample.text_masks)

        # 2. Batch text encoding
        # language_model.forward_batch expects List[List[str]]
        text_dict = self.language_model.forward_batch(batch_texts)
        # text_dict['embedded']: [B, C, hidden_dim]
        # text_dict['masks']: [B, C]

        # 3. Project to encoder dimension
        # text_feat_map expects [*, hidden_dim] and outputs [*, encoder_dim]
        B, C, D = text_dict['embedded'].shape
        embedded = text_dict['embedded'].view(B * C, D)
        embedded = self.text_feat_map(embedded)
        text_dict['embedded'] = embedded.view(B, C, -1)
        # [B, C, 256]

        num_classes = C

        # 4. Extract visual features
        visual_feats = self.extract_feat(batch_inputs)

        # 5. Forward through transformer
        # Note: forward_encoder will NOT expand since embedded is already [B, C, D]
        head_inputs_dict = self.forward_transformer(
            visual_feats, text_dict, batch_data_samples)

        # 6. Set text_token_mask and num_classes
        # Use the masks from text encoding (handles padding)
        if 'text_token_mask' not in head_inputs_dict or head_inputs_dict['text_token_mask'] is None:
            head_inputs_dict['text_token_mask'] = text_dict['masks']
        head_inputs_dict['num_classes'] = num_classes

        # 7. Add per-image text_token_mask and positive_maps to gt_instances
        for i, data_sample in enumerate(batch_data_samples):
            num_instances = len(data_sample.gt_instances)
            device = text_dict['embedded'].device

            # Per-image text mask: [num_instances, num_classes]
            # Each row uses the same mask for this image
            image_mask = text_dict['masks'][i]  # [C]
            data_sample.gt_instances.text_token_mask = image_mask.unsqueeze(0).expand(
                num_instances, -1).clone()

            # Create positive_maps [num_instances, num_classes]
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
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
            rescale (bool): Whether to rescale the results to original image.
                Defaults to True.

        Returns:
            list[:obj:`DetDataSample`]: Detection results of the input images.
            Each DetDataSample usually contains 'pred_instances'. The
            ``pred_instances`` usually contains the following keys:
            - scores (Tensor): Classification scores.
            - labels (Tensor): Labels of bboxes.
            - bboxes (Tensor): Bounding boxes.
        """
        # 1. Parse class names
        text_prompts = batch_data_samples[0].text
        class_names = self._parse_class_names(text_prompts)
        num_classes = len(class_names)

        # 2. Independent processing
        text_dict = self.language_model(class_names)

        # 3. Project to encoder dimension
        text_dict['embedded'] = self.text_feat_map(text_dict['embedded'])

        # 4. Extract visual features
        visual_feats = self.extract_feat(batch_inputs)

        # 5. Forward through transformer
        head_inputs_dict = self.forward_transformer(
            visual_feats, text_dict, batch_data_samples)

        # Add num_classes
        head_inputs_dict['num_classes'] = num_classes

        # 6. Head prediction
        results_list = self.bbox_head.predict(
            **head_inputs_dict,
            rescale=rescale,
            use_decoder_layer=self._get_use_decoder_layer(),
            batch_data_samples=batch_data_samples)

        # Post-process: add class names to data_sample (NOT result/InstanceData)
        for data_sample in batch_data_samples:
            # 將類別名稱存入 metainfo，這樣不會觸發長度檢查，且能被視覺化工具取用
            data_sample.set_metainfo({'class_names': class_names})

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)

        return batch_data_samples
