# Copyright (c) OpenMMLab. All rights reserved.
import copy
import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Linear
from mmengine.model import constant_init
from mmengine.structures import InstanceData
from torch import Tensor

from mmdet.models.losses import QualityFocalLoss
from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy, bbox_xyxy_to_cxcywh
from mmdet.utils import InstanceList, OptInstanceList, reduce_mean
from ..layers import inverse_sigmoid
from .grounding_dino_head import GroundingDINOHead



class SentenceLevelContrastiveEmbed(nn.Module):
    """Sentence-level contrastive learning for direct class-level classification.

    Unlike token-level ContrastiveEmbed which outputs [B, Q, max_text_len=256],
    this module outputs [B, Q, num_classes] directly, eliminating the need for
    token-to-class aggregation via positive_map.

    Key advantages:
    - Direct class scores (no aggregation needed)
    - Dynamic number of classes (no fixed max_text_len)
    - No padding overhead
    - Cleaner semantic separation

    Args:
        log_scale (Optional[Union[str, float]]): The initial value of a
          learnable parameter to multiply with the similarity
          matrix to normalize the output. Defaults to None.
          - If set to 'auto', the similarity matrix will be normalized by
            a fixed value ``sqrt(d_c)`` where ``d_c`` is the channel number.
          - If set to 'none' or ``None``, there is no normalization applied.
          - If set to a float number, the similarity matrix will be multiplied
            by ``exp(log_scale)``, where ``log_scale`` is learnable.
        bias (bool, optional): Whether to add bias to the output.
          If set to ``True``, a learnable bias that is initialized as -4.6
          will be added to the output. Useful when training from scratch.
          Defaults to False.

    Example:
        >>> embed = SentenceLevelContrastiveEmbed(log_scale='auto', bias=True)
        >>> visual_feat = torch.randn(2, 900, 256)  # [B, num_queries, D]
        >>> class_embeddings = torch.randn(80, 256)  # [C, D] - 80 classes
        >>> scores = embed(visual_feat, class_embeddings, num_classes=80)
        >>> print(scores.shape)  # [2, 900, 80] - Direct class scores!
    """

    def __init__(self,
                 log_scale: str = 'auto',  # 'clip', 'auto', or float value
                 bias: bool = True,        # Focal Loss initialization bias
                 score_calibration: bool = False):  # Disable calibration layer
        super().__init__()
        
        # 1. Scale 初始化 - CLIP-style temperature
        self._log_scale_mode = log_scale  # Store original mode for forward
        if log_scale == 'clip':
            # CLIP-style: learnable temperature initialized to log(100) ≈ 4.6
            # exp(4.6) ≈ 100, which is CLIP's default temperature
            # This MULTIPLIES cosine similarity, making logits in range [-100, 100]
            self.log_scale = nn.Parameter(
                torch.tensor(4.6052), requires_grad=True)
        elif isinstance(log_scale, float):
            # 如果傳入 float，設為可學習參數
            self.log_scale = nn.Parameter(
                torch.tensor(float(log_scale)), requires_grad=True)
        else:
            # 'auto' mode - will divide by sqrt(d) in forward
            self.log_scale = log_scale

        # 2. Bias 初始化 (通常與 CLIP-style 不兼容)
        self.bias = None
        if bias:
            # 只在非 CLIP 模式下使用 bias
            prior_prob = 0.01
            bias_value = -math.log((1 - prior_prob) / prior_prob)
            self.bias = nn.Parameter(
                torch.Tensor([bias_value]), requires_grad=True)

        # 3. Score Calibration Layer (NEW)
        # 用於校準最終 logits，解決 cosine similarity 偏低導致的分數過低問題
        # output = input * calib_scale + calib_bias
        self.score_calibration_enabled = score_calibration
        if score_calibration:
            # 初始化：scale=1, bias=+3.0
            # 原始 logits 約 -2.6，加上 bias=3.0 後 → +0.4 → sigmoid ≈ 0.6
            # 這提供了更好的起點，讓模型能夠學習區分
            self.calib_scale = nn.Parameter(torch.tensor(1.0), requires_grad=True)
            self.calib_bias = nn.Parameter(torch.tensor(3.0), requires_grad=True)

    def forward(self, visual_feat: Tensor, class_embeddings: Tensor,
                num_classes: int) -> Tensor:
        """Forward function for sentence-level classification.

        Args:
            visual_feat (Tensor): Visual features from decoder queries.
                Shape: [batch, num_queries, embed_dim]
            class_embeddings (Tensor): Sentence-level class embeddings.
                Shape: [num_classes, embed_dim] or [batch, num_classes, embed_dim]
            num_classes (int): Number of classes.

        Returns:
            Tensor: Classification scores.
                Shape: [batch, num_queries, num_classes]
                Direct class-level scores without token aggregation!

        Example:
            >>> # Sentence-level (this module)
            >>> visual_feat: [2, 900, 256]
            >>> class_embeddings: [80, 256]  # EOT embeddings
            >>> output: [2, 900, 80]  # Direct class scores!
            >>>
            >>> # vs Token-level (original)
            >>> visual_feat: [2, 900, 256]
            >>> text_tokens: [2, 320, 256]  # All tokens
            >>> output: [2, 900, 256]  # Token scores, need positive_map
        """
        """前向傳播

        Args:
            visual_feat: [B, num_queries, D] - 物體查詢特徵
            class_embeddings: [C, D] 或 [B, C, D] - 句子嵌入
            num_classes: C - 類別數量

        Returns:
            [B, num_queries, C] - 直接的類別分數
        """
        # =================================================================
        # L2 Normalization (only for CLIP-style)
        # - 'auto' mode: uses raw dot product like GroundingDINO
        # - 'clip' mode: uses L2 norm for cosine similarity
        # =================================================================
        # Only normalize for CLIP-style (not auto mode)
        if self._log_scale_mode == 'clip':
            visual_feat = F.normalize(visual_feat, p=2, dim=-1)
            class_embeddings = F.normalize(class_embeddings, p=2, dim=-1)

        # 1. 維度處理: 如需要，將 class_embeddings 擴展為 [B, C, D]
        if class_embeddings.dim() == 2:
            # [C, D] -> [B, C, D]
            B = visual_feat.size(0)
            class_embeddings = class_embeddings.unsqueeze(0).expand(B, -1, -1)

        # 2. 計算相似度: visual_feat @ class_embeddings.T
        # With L2 normalization, this is cosine similarity ∈ [-1, 1]
        res = torch.bmm(visual_feat, class_embeddings.transpose(1, 2))
        # res: [B, num_queries, C]

        # 3. 應用溫度係數
        if self._log_scale_mode == 'auto':
            # Attention-style: divide by sqrt(d)
            res = res / math.sqrt(visual_feat.shape[-1])
        elif isinstance(self.log_scale, nn.Parameter):
            # CLIP-style: multiply by learnable temperature
            # exp(4.6) ≈ 100, so cosine 0.5 → logit 50 → sigmoid ≈ 1.0
            res = res * self.log_scale.exp()
        elif self.log_scale is not None:
            # Fixed float value (rare)
            res = res * math.exp(float(self.log_scale))
        # else: log_scale is None → no scaling applied

        # 4. 添加偏置 (Focal Loss Initialization)
        if self.bias is not None:
            res = res + self.bias

        # 5. Score Calibration (NEW)
        # 用於校準 logits，將低 cosine similarity 映射到合理的分數範圍
        # 例如：原本 logits ≈ -2.6 (sigmoid ≈ 0.07)
        # 校準後：logits = -2.6 * scale + bias，模型學習合適的 scale 和 bias
        if self.score_calibration_enabled:
            res = res * self.calib_scale + self.calib_bias

        return res


@MODELS.register_module()
class GroundingDINOHeadIndependent(GroundingDINOHead):
    """GroundingDINO head with sentence-level classification.

    This head uses sentence-level contrastive learning instead of token-level,
    enabling direct class-level predictions without token aggregation.

    Key differences from GroundingDINOHead:
    - Uses SentenceLevelContrastiveEmbed instead of ContrastiveEmbed
    - No max_text_len parameter (dynamic based on num_classes)
    - Direct class scores without positive_map
    - Cleaner loss computation

    Args:
        contrastive_cfg (dict, optional): Contrastive config that contains
          keys like ``log_scale`` and ``bias``. Note: No max_text_len needed!
          Defaults to dict(log_scale='auto', bias=True).

    Example:
        >>> head = GroundingDINOHeadIndependent(
        ...     num_classes=80,
        ...     contrastive_cfg=dict(log_scale='auto', bias=True))
        >>> hidden_states = [torch.randn(2, 900, 256) for _ in range(6)]
        >>> memory_text = torch.randn(80, 256)  # [C, D] - sentence embeddings
        >>> cls_scores, bbox_preds = head(hidden_states, memory_text, num_classes=80)
        >>> print(cls_scores.shape)  # [6, 2, 900, 80] - Direct class scores!
    """

    def __init__(self,
                 contrastive_cfg=dict(log_scale='auto', bias=True),
                 layerwise_rank_preserve_cfg: Optional[Dict] = None,
                 **kwargs):
        # Extract num_classes from kwargs if provided, otherwise use 80 for COCO
        self.num_classes = kwargs.pop('num_classes', 80)
        self.contrastive_cfg = contrastive_cfg
        default_rank_preserve_cfg = dict(
            enable=False,
            loss_weight=1.0,
            margin_threshold=0.0,
            margin_delta=0.0)
        self.layerwise_rank_preserve_cfg = copy.deepcopy(
            default_rank_preserve_cfg)
        if layerwise_rank_preserve_cfg is not None:
            self.layerwise_rank_preserve_cfg.update(
                layerwise_rank_preserve_cfg)
        # No max_text_len needed for sentence-level!
        # But we need to pass it to parent's __init__ for compatibility
        # Parent extracts max_text_len from contrastive_cfg
        # Pass num_classes to parent (required by DINOHead)
        super().__init__(num_classes=self.num_classes,
                         contrastive_cfg=contrastive_cfg, **kwargs)
        if (self.layerwise_rank_preserve_cfg['enable']
                and not self._supports_layerwise_rank_preserve()):
            raise NotImplementedError(
                f'{self.__class__.__name__} does not support '
                'layerwise rank preserve loss.')

    def _supports_layerwise_rank_preserve(self) -> bool:
        """Whether this head supports the rank-preserve loss path."""
        return True

    def _init_layers(self) -> None:
        """Initialize classification branch and regression branch of head."""
        # Use SentenceLevelContrastiveEmbed instead of ContrastiveEmbed
        fc_cls = SentenceLevelContrastiveEmbed(**self.contrastive_cfg)

        # Regression branch (same as original)
        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, 4))
        reg_branch = nn.Sequential(*reg_branch)

        # Create classification and regression branches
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

    def init_weights(self) -> None:
        """Initialize weights of the head."""
        for m in self.reg_branches:
            constant_init(m[-1], 0, bias=0)
        nn.init.constant_(self.reg_branches[0][-1].bias.data[2:], -2.0)
        if self.as_two_stage:
            for m in self.reg_branches:
                nn.init.constant_(m[-1].bias.data[2:], 0.0)

    def forward(self, hidden_states: Tuple[Tensor],
                references: List[Tensor],  # 必須接收 references
                memory_text: Tensor,
                num_classes: int,
                **kwargs) -> Tuple[Tensor, Tensor]:
        """Forward function.
        
        Args:
            hidden_states (Tuple[Tensor]): Hidden states from decoder layers.
            references (List[Tensor]): List of reference points for each layer.
                Each element has shape [batch, num_queries, 4] or [batch, num_queries, 2].
            memory_text (Tensor): Sentence-level class embeddings.
            num_classes (int): Number of classes.
        """
        all_cls_scores = []
        all_bbox_preds = []

        for layer_id in range(len(hidden_states)):
            # 1. 獲取當前層的 reference points
            reference = references[layer_id]
            # 將 reference 轉回 logit 空間以便相加
            reference = inverse_sigmoid(reference)
            
            hidden_state = hidden_states[layer_id]

            # 2. 分類分支 (Sentence-level) - 保持不變
            cls_score = self.cls_branches[layer_id](
                visual_feat=hidden_state,
                class_embeddings=memory_text,
                num_classes=num_classes)

            # 3. 回歸分支 (BBox Refinement) - 關鍵修復
            tmp_reg_preds = self.reg_branches[layer_id](hidden_state)
            
            # DINO 邏輯：檢查 reference 維度 (2: cx,cy 或 4: cx,cy,w,h)
            if reference.shape[-1] == 4:
                # 加上偏移量
                tmp_reg_preds += reference
            else:
                # 如果只有 cx,cy，則只加前兩維
                assert reference.shape[-1] == 2
                tmp_reg_preds[..., :2] += reference
            
            # 4. 關鍵：使用 Sigmoid 將座標限制在 [0, 1]
            bbox_pred = tmp_reg_preds.sigmoid()

            all_cls_scores.append(cls_score)
            all_bbox_preds.append(bbox_pred)

        all_cls_scores = torch.stack(all_cls_scores)
        all_bbox_preds = torch.stack(all_bbox_preds)

        return all_cls_scores, all_bbox_preds

    def loss(self, hidden_states: Tensor, references: List[Tensor],
             memory_text: Tensor, text_token_mask: Tensor,
             enc_outputs_class: Tensor, enc_outputs_coord: Tensor,
             batch_data_samples: SampleList, dn_meta: Dict[str, int],
             num_classes: int) -> dict:
        
        # 修改調用方式，傳入 references
        all_cls_scores, all_bbox_preds = self(
            hidden_states, references, memory_text, num_classes)

        # 下面的代碼保持不變...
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
                use_decoder_layer: Optional[int] = None,
                decoder_readout_layers: Optional[Dict[str, int]] = None,
                **kwargs) -> InstanceList:
        """Predict method for sentence-level classification.

        Args:
            hidden_states (Tensor): Hidden states from decoder layers.
            references (List[Tensor]): Reference points from decoder.
            memory_text (Tensor): Sentence-level class embeddings [C, D].
            text_token_mask (Tensor): Not used (kept for compatibility).
            batch_data_samples (SampleList): Batch data samples.
            rescale (bool): Whether to rescale boxes to original image size.
            num_classes (int): Number of classes (required for sentence-level).
            **kwargs: Additional keyword arguments (e.g., enc_outputs_class,
                enc_outputs_coord, dn_meta from training mode - ignored).

        Returns:
            InstanceList: Detection results for each image.
        """
        # Extract num_classes if not provided
        if num_classes is None:
            num_classes = memory_text.shape[0]  # [C, D] -> C classes

        # Call forward with num_classes instead of text_token_mask
        outs = self(hidden_states, references, memory_text, num_classes)

        # Extract predictions
        all_cls_scores, all_bbox_preds = outs

        # Post-process predictions
        batch_img_metas = [
            data_samples.metainfo for data_samples in batch_data_samples
        ]

        # For sentence-level, no token_positive_map needed
        # Use direct class indices
        predictions = self.predict_by_feat(
            all_cls_scores,
            all_bbox_preds,
            batch_img_metas=batch_img_metas,
            batch_token_positive_maps=None,  # Not used for sentence-level
            rescale=rescale,
            use_decoder_layer=use_decoder_layer,
            decoder_readout_layers=decoder_readout_layers)

        return predictions

    def predict_by_feat(self,
                        all_layers_cls_scores: Tensor,
                        all_layers_bbox_preds: Tensor,
                        batch_img_metas: List[Dict],
                        batch_token_positive_maps: Optional[List[dict]] = None,
                        rescale: bool = False,
                        use_decoder_layer: Optional[int] = None,
                        decoder_readout_layers: Optional[Dict[str, int]] = None
                        ) -> InstanceList:
        """Transform output features into bbox results (sentence-level).

        For sentence-level, cls_scores are already [B, Q, C] (direct class scores),
        so no token aggregation via positive_map is needed.

        Args:
            all_layers_cls_scores (Tensor): Classification scores from all layers.
            all_layers_bbox_preds (Tensor): Bbox predictions from all layers.
            batch_img_metas (List[Dict]): Image meta information.
            batch_token_positive_maps (Optional[List[dict]]): Not used for
                sentence-level (kept for compatibility).
            rescale (bool): Whether to rescale boxes to original image size.

        Returns:
            InstanceList: Detection results for each image.
        """
        cls_layer_index, bbox_layer_index = self._get_prediction_layer_indices(
            all_layers_cls_scores.shape[0], use_decoder_layer,
            decoder_readout_layers)
        cls_scores = all_layers_cls_scores[cls_layer_index]
        bbox_preds = all_layers_bbox_preds[bbox_layer_index]
        result_list = []

        for img_id in range(len(batch_img_metas)):
            cls_score = cls_scores[img_id]
            bbox_pred = bbox_preds[img_id]
            img_meta = batch_img_metas[img_id]

            # For sentence-level: no token_positive_maps needed
            results = self._predict_by_feat_single(
                cls_score, bbox_pred,
                token_positive_maps=None,  # Pass None explicitly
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
        """Transform a single image's features into bbox results (sentence-level).

        Override parent method to correctly assign class labels for sentence-level
        processing. The parent method incorrectly sets all labels to 0 when
        token_positive_maps is None.

        Args:
            cls_score (Tensor): Box score logits from the last decoder layer.
                Shape [num_queries, num_classes] - direct class scores!
            bbox_pred (Tensor): Sigmoid outputs from the last decoder layer,
                with coordinate format (cx, cy, w, h) and shape [num_queries, 4].
            token_positive_maps (dict): Not used for sentence-level (always None).
            img_meta (dict): Image meta info.
            rescale (bool): If True, return boxes in original image space.

        Returns:
            InstanceData: Detection results containing scores, labels, bboxes.
        """
        assert len(cls_score) == len(bbox_pred)
        max_per_img = self.test_cfg.get('max_per_img', len(cls_score))
        img_shape = img_meta['img_shape']

        # Sentence-level: cls_score is [num_queries, num_classes]
        cls_score = cls_score.sigmoid()

        # Get top-k across ALL (query, class) pairs
        # This is the key fix: we need to find the best (query, class) combinations
        scores, indexes = cls_score.view(-1).topk(max_per_img)
        num_classes = cls_score.shape[-1]

        # Correctly compute class labels from flattened indices
        # indexes = query_idx * num_classes + class_idx
        det_labels = indexes % num_classes  # Extract class index
        bbox_index = indexes // num_classes  # Extract query index
        bbox_pred = bbox_pred[bbox_index]

        # Convert from normalized cxcywh to pixel xyxy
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

    def _get_targets_single(self, cls_score: Tensor, bbox_pred: Tensor,
                            gt_instances: InstanceData,
                            img_meta: dict) -> tuple:
        """Override parent to use class-level one-hot targets instead of token-level.

        For sentence-level processing:
        - Creates labels as [num_queries, num_classes] instead of [num_queries, 256]
        - Uses direct one-hot encoding based on gt_labels (class indices)
        - No token masking logic needed

        Args:
            cls_score (Tensor): Classification scores [num_queries, num_classes]
            bbox_pred (Tensor): Bbox predictions [num_queries, 4] in normalized xywh
            gt_instances (InstanceData): Ground truth with .bboxes and .labels
            img_meta (dict): Image meta information

        Returns:
            tuple: (labels, label_weights, bbox_targets, bbox_weights, pos_inds, neg_inds)
                - labels: [num_queries, num_classes] one-hot class targets
                - label_weights: [num_queries, num_classes] weights for each class
                - bbox_targets: [num_queries, 4] bbox regression targets
                - bbox_weights: [num_queries, 4] bbox regression weights
                - pos_inds: Positive query indices
                - neg_inds: Negative query indices
        """
        num_classes = cls_score.shape[-1]  # Dynamic: 80 for COCO
        num_bboxes = bbox_pred.size(0)

        # Convert bbox_pred from normalized xywh to unnormalized xyxy for matching
        img_h, img_w = img_meta['img_shape']
        factor = bbox_pred.new_tensor([img_w, img_h, img_w, img_h]).unsqueeze(0)
        bbox_pred_unnorm = bbox_cxcywh_to_xyxy(bbox_pred) * factor

        pred_instances = InstanceData(scores=cls_score, bboxes=bbox_pred_unnorm)

        # Hungarian matching (same as parent)
        assign_result = self.assigner.assign(
            pred_instances=pred_instances,
            gt_instances=gt_instances,
            img_meta=img_meta)

        gt_bboxes = gt_instances.bboxes
        gt_labels = gt_instances.labels  # [num_instances] - class indices 0-79

        # Get positive/negative indices from assignment
        pos_inds = torch.nonzero(
            assign_result.gt_inds > 0, as_tuple=False).squeeze(-1).unique()
        neg_inds = torch.nonzero(
            assign_result.gt_inds == 0, as_tuple=False).squeeze(-1).unique()
        pos_assigned_gt_inds = assign_result.gt_inds[pos_inds] - 1
        pos_gt_bboxes = gt_bboxes[pos_assigned_gt_inds.long(), :]

        # CLASS-LEVEL one-hot labels: [num_queries, num_classes]
        labels = bbox_pred.new_full(
            (num_bboxes, num_classes), 0, dtype=torch.float32)
        label_weights = bbox_pred.new_zeros((num_bboxes, num_classes))

        # ONE-HOT assignment for positive samples
        if len(pos_inds) > 0:
            for idx in range(len(pos_inds)):
                query_idx = pos_inds[idx]
                gt_idx = pos_assigned_gt_inds[idx]
                class_idx = gt_labels[gt_idx].long()

                labels[query_idx, class_idx] = 1.0
                label_weights[query_idx, :] = 1.0  # Weight all classes for this query

        # Negative samples: all zeros (background)
        if len(neg_inds) > 0:
            label_weights[neg_inds, :] = 1.0

        # Mask out padding classes from classification loss.
        # For GQA/Flickr images, classes beyond the actual phrase count are
        # padded with empty strings whose CLIP embeddings are meaningless.
        # Zeroing their weights prevents the model from wasting gradient
        # capacity learning to suppress semantically null embeddings.
        if (hasattr(gt_instances, 'text_token_mask')
                and gt_instances.text_token_mask is not None
                and len(gt_instances.text_token_mask) > 0):
            # text_token_mask: [num_instances, num_classes], True=valid, False=padding
            # All rows share the same per-image mask; use the first row.
            valid_mask = gt_instances.text_token_mask[0]  # [num_classes]
            label_weights = label_weights * valid_mask.float().unsqueeze(0)

        # Bbox targets (same as parent - in normalized xywh format)
        bbox_targets = torch.zeros_like(bbox_pred)
        bbox_weights = torch.zeros_like(bbox_pred)
        bbox_weights[pos_inds] = 1.0

        # Convert pos_gt_bboxes back to normalized xywh
        if len(pos_inds) > 0:
            pos_gt_bboxes_norm = bbox_xyxy_to_cxcywh(pos_gt_bboxes) / factor
            # Ensure dtype matches for AMP compatibility (fix float16/float32 mismatch)
            bbox_targets[pos_inds] = pos_gt_bboxes_norm.to(bbox_targets.dtype)

        return labels, label_weights, bbox_targets, bbox_weights, pos_inds, neg_inds

    def loss_by_feat_single(self, cls_scores: Tensor, bbox_preds: Tensor,
                            batch_gt_instances: InstanceList,
                            batch_img_metas: List[dict]) -> Tuple[Tensor]:
        """Override parent to skip token masking for sentence-level processing.

        For sentence-level, all classes are valid (no padding), so we skip the
        token masking logic from parent's implementation.

        Args:
            cls_scores (Tensor): Classification scores [batch, num_queries, num_classes]
            bbox_preds (Tensor): Bbox predictions [batch, num_queries, 4]
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of gt_instance
            batch_img_metas (list[dict]): Meta information of each image

        Returns:
            Tuple[Tensor]: Classification, bbox, and IoU losses
        """
        num_imgs = cls_scores.size(0)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        bbox_preds_list = [bbox_preds[i] for i in range(num_imgs)]

        # Get targets (calls our overridden _get_targets_single)
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,
                                           batch_gt_instances, batch_img_metas)
        return self._loss_by_feat_single_from_targets(
            cls_scores, bbox_preds, cls_reg_targets, batch_img_metas)

    def _loss_by_feat_single_from_targets(
            self, cls_scores: Tensor, bbox_preds: Tensor,
            cls_reg_targets: Tuple[List[Tensor], List[Tensor], List[Tensor],
                                   List[Tensor], int, int],
            batch_img_metas: List[dict]) -> Tuple[Tensor]:
        """Compute single-layer matching losses from cached targets."""
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg) = cls_reg_targets

        # Stack/concatenate targets
        labels = torch.stack(
            labels_list, 0)  # [batch, num_queries, num_classes]
        label_weights = torch.stack(
            label_weights_list, 0)  # [batch, num_queries, num_classes]
        bbox_targets = torch.cat(bbox_targets_list, 0)  # [batch*num_queries, 4]
        bbox_weights = torch.cat(bbox_weights_list, 0)  # [batch*num_queries, 4]

        # Padding class masking is handled inside _get_targets_single via
        # label_weights, so no additional masking is needed here.
        # Flatten for loss computation
        cls_scores = cls_scores.reshape(-1, cls_scores.size(-1))  # [batch*num_queries, num_classes]
        labels = labels.reshape(-1, labels.size(-1))  # [batch*num_queries, num_classes]
        label_weights = label_weights.reshape(-1, label_weights.size(-1))  # [batch*num_queries, num_classes]

        # Classification loss
        cls_avg_factor = num_total_pos * 1.0 + num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(cls_scores.new_tensor([cls_avg_factor]))
        cls_avg_factor = max(cls_avg_factor, 1)

        if isinstance(self.loss_cls, QualityFocalLoss):
            raise NotImplementedError(
                'QualityFocalLoss for GroundingDINOHeadIndependent is not supported.')
        else:
            loss_cls = self.loss_cls(
                cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # Normalize num_total_pos
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # Bbox regression loss
        # Call parent's bbox loss computation (includes rescaling)
        # Parent class (GroundingDINOHead) handles bbox rescaling correctly
        bbox_preds_flatten = bbox_preds.reshape(-1, 4)

        # Construct factors for rescaling bboxes (copied from parent)
        factors = []
        for img_meta, bbox_pred in zip(batch_img_metas, bbox_preds):
            img_h, img_w = img_meta['img_shape']
            factor = bbox_pred.new_tensor([img_w, img_h, img_w,
                                           img_h]).unsqueeze(0).repeat(
                                               bbox_pred.size(0), 1)
            factors.append(factor)
        factors = torch.cat(factors, 0)

        # Rescale bboxes to pixel coordinates for IoU loss
        bboxes = bbox_cxcywh_to_xyxy(bbox_preds_flatten) * factors
        bboxes_gt = bbox_cxcywh_to_xyxy(bbox_targets) * factors

        # IoU loss
        loss_iou = self.loss_iou(
            bboxes, bboxes_gt, bbox_weights, avg_factor=num_total_pos)

        # L1 loss on normalized coordinates
        loss_bbox = self.loss_bbox(
            bbox_preds_flatten, bbox_targets, bbox_weights, avg_factor=num_total_pos)

        return loss_cls, loss_bbox, loss_iou

    def loss_by_feat(
        self,
        all_layers_cls_scores: Tensor,
        all_layers_bbox_preds: Tensor,
        enc_cls_scores: Tensor,
        enc_bbox_preds: Tensor,
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict],
        dn_meta: Optional[Dict[str, int]],
        batch_gt_instances_ignore: OptInstanceList = None
    ) -> Dict[str, Tensor]:
        """Loss function with cached matching targets for sentence-level head."""
        assert batch_gt_instances_ignore is None, (
            f'{self.__class__.__name__} only supports '
            'batch_gt_instances_ignore=None.')

        if dn_meta is None:
            (all_layers_matching_cls_scores,
             all_layers_matching_bbox_preds) = (
                 all_layers_cls_scores, all_layers_bbox_preds)
            all_layers_denoising_cls_scores = None
            all_layers_denoising_bbox_preds = None
        else:
            (all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
             all_layers_denoising_cls_scores,
             all_layers_denoising_bbox_preds) = self.split_outputs(
                 all_layers_cls_scores, all_layers_bbox_preds, dn_meta)

        losses_cls = []
        losses_bbox = []
        losses_iou = []
        all_layers_targets = []
        num_layers = all_layers_matching_cls_scores.shape[0]

        for layer_idx in range(num_layers):
            cls_scores = all_layers_matching_cls_scores[layer_idx]
            bbox_preds = all_layers_matching_bbox_preds[layer_idx]
            cls_scores_list = [cls_scores[i] for i in range(cls_scores.size(0))]
            bbox_preds_list = [bbox_preds[i] for i in range(bbox_preds.size(0))]
            cls_reg_targets = self.get_targets(
                cls_scores_list, bbox_preds_list, batch_gt_instances,
                batch_img_metas)
            all_layers_targets.append(cls_reg_targets)
            loss_cls, loss_bbox, loss_iou = (
                self._loss_by_feat_single_from_targets(
                    cls_scores, bbox_preds, cls_reg_targets, batch_img_metas))
            losses_cls.append(loss_cls)
            losses_bbox.append(loss_bbox)
            losses_iou.append(loss_iou)

        loss_dict = dict(
            loss_cls=losses_cls[-1],
            loss_bbox=losses_bbox[-1],
            loss_iou=losses_iou[-1])
        for layer_idx, (loss_cls, loss_bbox, loss_iou) in enumerate(
                zip(losses_cls[:-1], losses_bbox[:-1], losses_iou[:-1])):
            loss_dict[f'd{layer_idx}.loss_cls'] = loss_cls
            loss_dict[f'd{layer_idx}.loss_bbox'] = loss_bbox
            loss_dict[f'd{layer_idx}.loss_iou'] = loss_iou

        if enc_cls_scores is not None:
            enc_loss_cls, enc_losses_bbox, enc_losses_iou = (
                self.loss_by_feat_single(
                    enc_cls_scores, enc_bbox_preds,
                    batch_gt_instances=batch_gt_instances,
                    batch_img_metas=batch_img_metas))
            loss_dict['enc_loss_cls'] = enc_loss_cls
            loss_dict['enc_loss_bbox'] = enc_losses_bbox
            loss_dict['enc_loss_iou'] = enc_losses_iou

        if (all_layers_denoising_cls_scores is not None
                and all_layers_denoising_cls_scores.size(2) > 0):
            dn_losses_cls, dn_losses_bbox, dn_losses_iou = self.loss_dn(
                all_layers_denoising_cls_scores,
                all_layers_denoising_bbox_preds,
                batch_gt_instances=batch_gt_instances,
                batch_img_metas=batch_img_metas,
                dn_meta=dn_meta)
            loss_dict['dn_loss_cls'] = dn_losses_cls[-1]
            loss_dict['dn_loss_bbox'] = dn_losses_bbox[-1]
            loss_dict['dn_loss_iou'] = dn_losses_iou[-1]
            for layer_idx, (loss_cls, loss_bbox, loss_iou) in enumerate(
                    zip(dn_losses_cls[:-1], dn_losses_bbox[:-1],
                        dn_losses_iou[:-1])):
                loss_dict[f'd{layer_idx}.dn_loss_cls'] = loss_cls
                loss_dict[f'd{layer_idx}.dn_loss_bbox'] = loss_bbox
                loss_dict[f'd{layer_idx}.dn_loss_iou'] = loss_iou

        if self.layerwise_rank_preserve_cfg['enable']:
            loss_rank_preserve, rank_preserve_log_vars = (
                self._compute_rank_preserve_loss(
                    all_layers_matching_cls_scores, all_layers_targets))
            loss_dict['loss_rank_preserve'] = loss_rank_preserve
            loss_dict.update(rank_preserve_log_vars)

        return loss_dict

    def _compute_rank_preserve_loss(
            self, all_layers_matching_cls_scores: Tensor,
            all_layers_targets: List[Tuple[List[Tensor], List[Tensor],
                                           List[Tensor], List[Tensor], int,
                                           int]]) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Compute cross-layer margin preservation loss and diagnostics."""
        cfg = self.layerwise_rank_preserve_cfg
        total_loss = all_layers_matching_cls_scores.new_zeros(())
        num_valid = all_layers_matching_cls_scores.new_zeros((1,))
        num_positive = all_layers_matching_cls_scores.new_zeros((1,))
        pairs_with_active_queries = all_layers_matching_cls_scores.new_zeros((1,))
        margin_l_sum = all_layers_matching_cls_scores.new_zeros((1,))
        margin_l1_sum = all_layers_matching_cls_scores.new_zeros((1,))
        margin_drop_sum = all_layers_matching_cls_scores.new_zeros((1,))
        margin_threshold = cfg['margin_threshold']
        margin_delta = cfg['margin_delta']

        for layer_idx in range(all_layers_matching_cls_scores.shape[0] - 1):
            cls_scores = all_layers_matching_cls_scores[layer_idx]
            next_cls_scores = all_layers_matching_cls_scores[layer_idx + 1]
            labels_list, label_weights_list = all_layers_targets[layer_idx][:2]

            for img_idx, (labels, label_weights) in enumerate(
                    zip(labels_list, label_weights_list)):
                pos_mask = labels.sum(dim=-1) > 0
                if not pos_mask.any():
                    continue

                valid_class_mask = label_weights > 0
                gt_mask = labels.bool()
                gt_valid = (gt_mask & valid_class_mask).any(dim=-1)
                neg_candidate_mask = valid_class_mask & (~gt_mask)
                has_negative_candidate = neg_candidate_mask.any(dim=-1)

                cls_scores_img = cls_scores[img_idx]
                next_cls_scores_img = next_cls_scores[img_idx]
                z_pos = (cls_scores_img * labels).sum(dim=-1)
                z_pos_next = (next_cls_scores_img * labels).sum(dim=-1)

                neg_fill_value = torch.finfo(cls_scores_img.dtype).min
                z_neg = cls_scores_img.masked_fill(
                    ~neg_candidate_mask, neg_fill_value).max(dim=-1).values
                z_neg_next = next_cls_scores_img.masked_fill(
                    ~neg_candidate_mask, neg_fill_value).max(dim=-1).values

                margin = z_pos - z_neg
                margin_next = z_pos_next - z_neg_next
                positive_mask = pos_mask & gt_valid & has_negative_candidate
                if positive_mask.any():
                    num_positive = num_positive + positive_mask.sum()

                active = positive_mask & (
                    margin > margin_threshold)
                if not active.any():
                    continue

                pairs_with_active_queries = pairs_with_active_queries + 1
                loss = F.relu(margin[active].detach() + margin_delta -
                              margin_next[active])
                total_loss = total_loss + loss.sum()
                num_valid = num_valid + active.sum()
                margin_l_sum = margin_l_sum + margin[active].sum()
                margin_l1_sum = margin_l1_sum + margin_next[active].sum()
                margin_drop_sum = margin_drop_sum + (
                    margin[active] - margin_next[active]).sum()

        reduced_num_valid = reduce_mean(num_valid)
        reduced_num_positive = reduce_mean(num_positive)
        valid_denom = torch.clamp(reduced_num_valid, min=1)
        positive_denom = torch.clamp(reduced_num_positive, min=1)
        loss_rank_preserve = total_loss / valid_denom.item() * cfg['loss_weight']

        log_vars = dict(
            rank_preserve_num_valid=reduced_num_valid.detach(),
            rank_preserve_num_positive=reduced_num_positive.detach(),
            rank_preserve_active_ratio=(
                reduced_num_valid / positive_denom).detach(),
            rank_preserve_margin_l_mean=(
                reduce_mean(margin_l_sum) / valid_denom).detach(),
            rank_preserve_margin_l1_mean=(
                reduce_mean(margin_l1_sum) / valid_denom).detach(),
            rank_preserve_margin_drop_mean=(
                reduce_mean(margin_drop_sum) / valid_denom).detach(),
            rank_preserve_pairs_with_active_queries=(
                reduce_mean(pairs_with_active_queries)).detach(),
        )
        return loss_rank_preserve, log_vars

    def _get_dn_targets_single(self, gt_instances: InstanceData,
                               img_meta: dict, dn_meta: dict) -> tuple:
        """Override parent to generate class-level DN targets.

        For sentence-level processing, DN targets use one-hot class labels
        [num_denoising_queries, num_classes] instead of token-level labels.

        Args:
            gt_instances (InstanceData): GT instances with .bboxes and .labels
            img_meta (dict): Image meta information
            dn_meta (dict): DN meta info with 'num_denoising_queries' and
                'num_denoising_groups'

        Returns:
            tuple: (labels, label_weights, bbox_targets, bbox_weights,
                pos_inds, neg_inds)
                - labels: [num_denoising_queries, num_classes] one-hot targets
                - label_weights: [num_denoising_queries] scalar weights
                - bbox_targets: [num_denoising_queries, 4] bbox regression
                    targets
                - bbox_weights: [num_denoising_queries, 4] bbox regression
                    weights
                - pos_inds: Positive DN query indices
                - neg_inds: Negative DN query indices
        """
        # Extract DN meta info
        num_groups = dn_meta['num_denoising_groups']
        num_denoising_queries = dn_meta['num_denoising_queries']
        num_queries_each_group = num_denoising_queries // num_groups

        device = gt_instances.bboxes.device
        gt_bboxes = gt_instances.bboxes  # [num_instances, 4] unnormalized xyxy
        gt_labels = gt_instances.labels  # [num_instances] class indices
        num_gt = len(gt_bboxes)

        # Get num_classes from self (set in __init__)
        num_classes = self.num_classes

        # Generate positive/negative indices for DN queries
        # DN assigns each GT to multiple queries across groups
        if num_gt > 0:
            # Each GT gets assigned to one query per group
            # Positive assignment: each GT replicated across groups
            # GT 0 → queries [0, num_queries_each_group, 2*num_queries_each_group, ...]
            # GT 1 → queries [1, num_queries_each_group+1, 2*num_queries_each_group+1, ...]

            t = torch.arange(num_gt, dtype=torch.long, device=device)
            t = t.unsqueeze(0).repeat(num_groups, 1)  # [num_groups, num_gt]

            # Only use first num_gt queries per group (rest are padding)
            if num_gt <= num_queries_each_group // 2:
                pos_assigned_gt_inds = t.flatten()  # [num_groups * num_gt]
                pos_inds = torch.arange(
                    num_groups, dtype=torch.long, device=device)
                pos_inds = pos_inds.unsqueeze(1) * num_queries_each_group + t
                pos_inds = pos_inds.flatten()  # [num_groups * num_gt]
            else:
                # Too many GTs, shouldn't happen normally
                pos_assigned_gt_inds = t.flatten()
                pos_inds = torch.arange(
                    num_groups, dtype=torch.long, device=device)
                pos_inds = pos_inds.unsqueeze(1) * num_queries_each_group + t
                pos_inds = pos_inds.flatten()
        else:
            pos_inds = pos_assigned_gt_inds = \
                gt_bboxes.new_tensor([], dtype=torch.long)

        # For DN, negative queries are second half of each group
        neg_inds = pos_inds + num_queries_each_group // 2

        # CLASS-LEVEL labels: [num_denoising_queries, num_classes]
        labels = gt_bboxes.new_full(
            (num_denoising_queries, num_classes), 0, dtype=torch.float32)

        # ONE-HOT assignment for positive DN queries
        if len(pos_inds) > 0:
            for idx in range(len(pos_inds)):
                query_idx = pos_inds[idx]
                gt_idx = pos_assigned_gt_inds[idx]
                class_idx = gt_labels[gt_idx].long()
                labels[query_idx, class_idx] = 1.0

        # Label weights: scalar per query (not per class!)
        label_weights = gt_bboxes.new_ones(num_denoising_queries)

        # Bbox targets: [num_denoising_queries, 4] in normalized xywh format
        bbox_targets = torch.zeros(num_denoising_queries, 4, device=device)
        bbox_weights = torch.zeros(num_denoising_queries, 4, device=device)
        bbox_weights[pos_inds] = 1.0

        # Normalize GT bboxes to [0, 1]
        img_h, img_w = img_meta['img_shape']
        factor = gt_bboxes.new_tensor([img_w, img_h, img_w,
                                       img_h]).unsqueeze(0)
        gt_bboxes_normalized = gt_bboxes / factor
        gt_bboxes_normalized_cxcywh = bbox_xyxy_to_cxcywh(
            gt_bboxes_normalized)

        # Assign to positive DN queries
        if len(pos_inds) > 0:
            bbox_targets[pos_inds] = gt_bboxes_normalized_cxcywh[
                pos_assigned_gt_inds]

        return (labels, label_weights, bbox_targets, bbox_weights, pos_inds,
                neg_inds)

    def _loss_dn_single(self, dn_cls_scores: Tensor, dn_bbox_preds: Tensor,
                        batch_gt_instances: InstanceList,
                        batch_img_metas: List[dict],
                        dn_meta: Dict[str, int]) -> Tuple[Tensor]:
        """Override parent to compute DN losses without token masking.

        For sentence-level processing, DN classification uses class-level
        labels without token masking.

        Args:
            dn_cls_scores (Tensor): DN classification scores
                [batch, num_dn_queries, num_classes]
            dn_bbox_preds (Tensor): DN bbox predictions
                [batch, num_dn_queries, 4]
            batch_gt_instances (list[InstanceData]): GT instances for batch
            batch_img_metas (list[dict]): Image meta info for batch
            dn_meta (dict): DN meta info with 'num_denoising_queries' and
                'num_denoising_groups'

        Returns:
            tuple[Tensor]: (loss_cls, loss_bbox, loss_iou) for DN queries
        """
        # Get DN targets (calls our overridden _get_dn_targets_single)
        cls_reg_targets = self.get_dn_targets(batch_gt_instances,
                                              batch_img_metas, dn_meta)
        (labels_list, label_weights_list, bbox_targets_list,
         bbox_weights_list, num_total_pos,
         num_total_neg) = cls_reg_targets

        # Stack targets across batch
        labels = torch.stack(labels_list, 0)  # [batch, num_dn_queries, num_classes]
        label_weights = torch.stack(label_weights_list,
                                     0)  # [batch, num_dn_queries]
        bbox_targets = torch.cat(bbox_targets_list,
                                 0)  # [batch*num_dn_queries, 4]
        bbox_weights = torch.cat(bbox_weights_list,
                                 0)  # [batch*num_dn_queries, 4]

        # Padding class masking is handled via label_weights (consistent with
        # the main loss path in loss_by_feat_single / _get_targets_single).
        # Flatten batch dimension for loss computation
        cls_scores = dn_cls_scores.reshape(
            -1, dn_cls_scores.size(-1))  # [batch*num_dn_queries, num_classes]
        labels = labels.reshape(-1,
                                labels.size(-1))  # [batch*num_dn_queries, num_classes]

        # Expand label_weights to match class dimension for weighting
        label_weights = label_weights.reshape(-1, 1).expand(
            -1, labels.size(-1)).clone()  # [batch*num_dn_queries, num_classes]

        # Mask out padding classes from DN classification loss.
        # self.text_masks: [B, C] set in self.loss() — True=valid, False=padding.
        if (hasattr(self, 'text_masks') and self.text_masks is not None
                and self.text_masks.shape[-1] == labels.size(-1)):
            batch_size = dn_cls_scores.size(0)
            num_dn = dn_cls_scores.size(1)
            # Expand [B, C] → [B, num_dn, C] → [B*num_dn, C]
            expanded_mask = (
                self.text_masks.unsqueeze(1)
                .expand(batch_size, num_dn, -1)
                .reshape(-1, self.text_masks.size(-1)))  # [B*num_dn, C]
            label_weights = label_weights * expanded_mask.float()

        # Classification loss
        cls_avg_factor = \
            num_total_pos * 1.0 + num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))
        cls_avg_factor = max(cls_avg_factor, 1)

        if isinstance(self.loss_cls, QualityFocalLoss):
            bg_class_ind = self.num_classes
            pos_inds = ((labels >= 0) &
                       (labels < bg_class_ind)).nonzero().squeeze(1)
            scores = cls_scores[pos_inds]
            labels_target = labels[pos_inds]
            label_weights_target = label_weights[pos_inds]

            loss_cls = self.loss_cls(
                scores,
                labels_target,
                label_weights_target,
                avg_factor=cls_avg_factor)
        else:
            loss_cls = self.loss_cls(
                cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # Bbox loss - need to rescale to pixel coordinates for IoU loss!
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # Construct factors for rescaling bboxes to pixel coordinates
        factors = []
        for img_meta, bbox_pred in zip(batch_img_metas, dn_bbox_preds):
            img_h, img_w = img_meta['img_shape']
            factor = bbox_pred.new_tensor([img_w, img_h, img_w,
                                           img_h]).unsqueeze(0).repeat(
                                               bbox_pred.size(0), 1)
            factors.append(factor)
        factors = torch.cat(factors)

        # DETR regresses relative position (cxcywh) normalized by image size
        # Need to rescale for IoU loss computation
        bbox_preds = dn_bbox_preds.reshape(-1, 4)
        bboxes = bbox_cxcywh_to_xyxy(bbox_preds) * factors
        bboxes_gt = bbox_cxcywh_to_xyxy(bbox_targets) * factors

        # GIoU loss on pixel coordinates
        loss_iou = self.loss_iou(
            bboxes, bboxes_gt, bbox_weights, avg_factor=num_total_pos)

        # L1 loss on normalized coordinates
        loss_bbox = self.loss_bbox(
            bbox_preds, bbox_targets, bbox_weights, avg_factor=num_total_pos)

        return loss_cls, loss_bbox, loss_iou
