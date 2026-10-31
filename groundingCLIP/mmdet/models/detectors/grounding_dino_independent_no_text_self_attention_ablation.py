# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingCLIP ablation detector for encoder/proposal studies."""

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.init import normal_

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList
from ..layers import (GroundingDinoTransformerEncoder_NoTextSelfAttention,
                      SinePositionalEncoding)
from ..layers.transformer import GroundingDinoTransformerDecoder
from ..layers.transformer.utils import inverse_sigmoid
from .deformable_detr import DeformableDETR, MultiScaleDeformableAttention
from .grounding_dino_independent_no_text_self_attention import (
    GroundingDINOIndependentNoTextSelfAttention)


@MODELS.register_module()
class GroundingDINOIndependentNoTextSelfAttentionAblation(
        GroundingDINOIndependentNoTextSelfAttention):
    """GroundingCLIP no-text-self-attention ablation detector.

    This detector supports two orthogonal ablations:

    - Keep or remove the transformer encoder via ``use_encoder``.
    - Use encoder top-k proposals or learned grid references via
      ``proposal_init``.
    """

    def __init__(self,
                 *args,
                 use_encoder: bool = True,
                 proposal_init: str = "encoder_topk",
                 grid_size: int = 30,
                 grid_init_wh: float = 0.1,
                 **kwargs) -> None:
        if proposal_init not in {"encoder_topk", "learned_grid"}:
            raise ValueError(
                "proposal_init must be either 'encoder_topk' or "
                f"'learned_grid', got {proposal_init!r}.")
        if not use_encoder and proposal_init == "encoder_topk":
            raise ValueError(
                "proposal_init='encoder_topk' requires use_encoder=True.")

        self.use_encoder = use_encoder
        self.proposal_init = proposal_init
        self.grid_size = grid_size
        self.grid_init_wh = grid_init_wh
        super().__init__(*args, **kwargs)

        if self.proposal_init == "learned_grid":
            expected_num_queries = self.grid_size * self.grid_size
            if self.num_queries != expected_num_queries:
                raise ValueError(
                    "learned_grid requires num_queries to match "
                    f"grid_size^2, got num_queries={self.num_queries} and "
                    f"grid_size={self.grid_size}.")

    def _init_layers(self) -> None:
        """Initialize layers for the ablation variants."""
        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)
        if self.use_encoder:
            self.encoder = GroundingDinoTransformerEncoder_NoTextSelfAttention(
                **self.encoder)
        else:
            self.encoder = None
        self.decoder = GroundingDinoTransformerDecoder(**self.decoder)
        self.embed_dims = (
            self.encoder.embed_dims
            if self.encoder is not None else self.decoder.embed_dims)
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        num_feats = self.positional_encoding.num_feats
        assert num_feats * 2 == self.embed_dims, (
            "embed_dims should be exactly 2 times of num_feats. "
            f"Found {self.embed_dims} and {num_feats}.")

        self.level_embed = nn.Parameter(
            torch.Tensor(self.num_feature_levels, self.embed_dims))
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)

        self.language_model = MODELS.build(self.language_model_cfg)
        self.text_feat_map = nn.Linear(
            self.language_model.language_backbone.body.language_dim,
            self.embed_dims,
            bias=True)
        if self.proposal_init == "learned_grid":
            self.reference_point_embedding = nn.Embedding(self.num_queries, 4)

    def init_weights(self) -> None:
        """Initialize weights while supporting the no-encoder variant."""
        if self.use_encoder:
            super().init_weights()
        else:
            super(DeformableDETR, self).init_weights()
            for coder in (self.decoder, ):
                for param in coder.parameters():
                    if param.dim() > 1:
                        nn.init.xavier_uniform_(param)
            for module in self.modules():
                if isinstance(module, MultiScaleDeformableAttention):
                    module.init_weights()
            nn.init.xavier_uniform_(self.memory_trans_fc.weight)
            nn.init.xavier_uniform_(self.query_embedding.weight)
            normal_(self.level_embed)
            if isinstance(self.text_feat_map, nn.Linear):
                nn.init.constant_(self.text_feat_map.bias.data, 0)
                nn.init.xavier_uniform_(self.text_feat_map.weight.data)

        if self.proposal_init == "learned_grid":
            self._init_reference_point_embedding()

    def _init_reference_point_embedding(self) -> None:
        """Initialize learned references from a regular grid."""
        centers = (torch.arange(self.grid_size, dtype=torch.float32) + 0.5)
        centers = centers / self.grid_size
        grid_y, grid_x = torch.meshgrid(centers, centers, indexing="ij")
        wh = torch.full_like(grid_x.reshape(-1), self.grid_init_wh)
        reference_boxes = torch.stack(
            [grid_x.reshape(-1), grid_y.reshape(-1), wh, wh], dim=-1)
        reference_boxes = inverse_sigmoid(reference_boxes, eps=1e-3)
        with torch.no_grad():
            self.reference_point_embedding.weight.copy_(reference_boxes)

    @staticmethod
    def _expand_text_inputs(feat: Tensor, text_dict: Dict) -> Tuple[Tensor,
                                                                    Tensor]:
        """Expand sentence-level text features to the batch dimension."""
        memory_text = text_dict["embedded"]
        text_token_mask = text_dict.get("masks")

        batch_size = feat.size(0)
        if memory_text.dim() == 2:
            num_classes, embed_dims = memory_text.shape
            memory_text = memory_text.unsqueeze(0).expand(batch_size,
                                                          num_classes,
                                                          embed_dims)
        if text_token_mask is not None and text_token_mask.dim() == 1:
            text_token_mask = text_token_mask.unsqueeze(0).expand(
                batch_size, -1)
        return memory_text, text_token_mask

    def forward_encoder(self, feat: Tensor, feat_mask: Tensor,
                        feat_pos: Tensor, spatial_shapes: Tensor,
                        level_start_index: Tensor, valid_ratios: Tensor,
                        text_dict: Dict) -> Dict:
        """Forward encoder or bypass it for the decoder-only variant."""
        if self.use_encoder:
            return super().forward_encoder(
                feat=feat,
                feat_mask=feat_mask,
                feat_pos=feat_pos,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                text_dict=text_dict)

        memory_text, text_token_mask = self._expand_text_inputs(feat, text_dict)
        return dict(
            memory=feat + feat_pos,
            memory_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            memory_text=memory_text,
            text_token_mask=text_token_mask)

    def _get_matching_query(self, batch_size: int) -> Tensor:
        """Build decoder content queries for matching slots."""
        query = self.query_embedding.weight[:, None, :]
        return query.repeat(1, batch_size, 1).transpose(0, 1)

    def _get_learned_reference_logits(self, batch_size: int) -> Tensor:
        """Expand learned 4D references to the current batch size."""
        return self.reference_point_embedding.weight.unsqueeze(0).expand(
            batch_size, -1, -1)

    def pre_decoder(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        spatial_shapes: Tensor,
        memory_text: Tensor,
        text_token_mask: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict, Dict]:
        """Prepare decoder inputs for encoder-topk or learned-grid init."""
        if self.proposal_init == "encoder_topk":
            return super().pre_decoder(
                memory=memory,
                memory_mask=memory_mask,
                spatial_shapes=spatial_shapes,
                memory_text=memory_text,
                text_token_mask=text_token_mask,
                batch_data_samples=batch_data_samples)

        batch_size = memory.shape[0]
        query = self._get_matching_query(batch_size)
        reference_points = self._get_learned_reference_logits(batch_size)

        if self.training:
            dn_label_query, dn_bbox_query, dn_mask, dn_meta = \
                self.dn_query_generator(batch_data_samples)
            query = torch.cat([dn_label_query, query], dim=1)
            reference_points = torch.cat([dn_bbox_query, reference_points],
                                         dim=1)
        else:
            dn_mask, dn_meta = None, None

        decoder_inputs_dict = dict(
            query=query,
            memory=memory,
            reference_points=reference_points.sigmoid(),
            dn_mask=dn_mask,
            memory_text=memory_text,
            text_attention_mask=~text_token_mask
            if text_token_mask is not None else None,
        )

        head_inputs_dict = dict(
            memory_text=memory_text,
            text_token_mask=text_token_mask,
        )
        if self.training:
            head_inputs_dict.update(
                enc_outputs_class=None,
                enc_outputs_coord=None,
                dn_meta=dn_meta)

        return decoder_inputs_dict, head_inputs_dict
