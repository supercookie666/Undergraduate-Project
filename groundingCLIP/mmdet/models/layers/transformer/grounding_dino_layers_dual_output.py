# Copyright (c) OpenMMLab. All rights reserved.
"""Dual-output decoder layers that separate cls and loc hidden states."""

from copy import deepcopy
from typing import Tuple

import torch
import torch.nn as nn
from mmengine.model import ModuleList
from torch import Tensor

from .dino_layers import DinoTransformerDecoder
from .grounding_dino_layers_v3 import (
    GroundingDinoTransformerDecoderLayerV3Simple,
    GroundingDinoTransformerDecoderV3Simple)
from .utils import MLP, coordinate_to_encoding, inverse_sigmoid


class GroundingDinoTransformerDecoderLayerDualOutput(
        GroundingDinoTransformerDecoderLayerV3Simple):
    """Decoder layer returning separate cls-aligned and loc-refined outputs.

    Identical computation to the parent layer, but returns a tuple:
    - cls_output: hidden state after text cross-attention (text-aligned)
    - loc_output: hidden state after image cross-attention + FFN (spatial)
    """

    def forward(self,
                query: Tensor,
                key: Tensor = None,
                value: Tensor = None,
                query_pos: Tensor = None,
                key_pos: Tensor = None,
                self_attn_mask: Tensor = None,
                cross_attn_mask: Tensor = None,
                key_padding_mask: Tensor = None,
                memory_text: Tensor = None,
                text_attention_mask: Tensor = None,
                **kwargs) -> Tuple[Tensor, Tensor]:
        """Forward with dual output tap point.

        Returns:
            tuple[Tensor, Tensor]:
                - cls_output: text-aligned state [bs, num_queries, dim]
                - loc_output: spatially-refined state [bs, num_queries, dim]
        """
        # 1. Self-attention
        query = self.self_attn(
            query=query,
            key=query,
            value=query,
            query_pos=query_pos,
            key_pos=query_pos,
            attn_mask=self_attn_mask,
            **kwargs)
        query = self.norms[0](query)

        # 2. Text cross-attention
        query = self.cross_attn_text(
            query=query,
            memory_text=memory_text,
            query_pos=query_pos,
            text_attention_mask=text_attention_mask)
        query = self.norms[1](query)

        # TAP: text-aligned state for classification
        cls_output = query

        # 3. Image cross-attention
        query = self.cross_attn(
            query=query,
            key=key,
            value=value,
            query_pos=query_pos,
            key_pos=key_pos,
            attn_mask=cross_attn_mask,
            key_padding_mask=key_padding_mask,
            **kwargs)
        query = self.norms[2](query)

        # 4. FFN
        query = self.ffn(query)
        query = self.norms[3](query)

        loc_output = query
        return cls_output, loc_output


class GroundingDinoTransformerDecoderDualOutput(
        GroundingDinoTransformerDecoderV3Simple):
    """Decoder maintaining separate cls and loc intermediate outputs.

    Each layer returns (cls_state, loc_state). The next layer receives
    loc_state as input. cls_state is used for classification heads,
    loc_state for regression heads and reference point refinement.
    """

    def _init_layers(self) -> None:
        """Build decoder layers with dual-output variant."""
        layer_cfg = deepcopy(self.layer_cfg)
        layer_cfg["clip_dim"] = self.clip_dim
        self.layers = ModuleList([
            GroundingDinoTransformerDecoderLayerDualOutput(**layer_cfg)
            for _ in range(self.num_layers)
        ])
        self.embed_dims = self.layers[0].embed_dims
        if self.post_norm_cfg is not None:
            raise ValueError(f"There is no post_norm in {self._get_name()}")
        self.ref_point_head = MLP(self.embed_dims * 2, self.embed_dims,
                                  self.embed_dims, 2)
        self.norm = nn.LayerNorm(self.embed_dims)

    def forward(self, query: Tensor, value: Tensor, key_padding_mask: Tensor,
                self_attn_mask: Tensor, reference_points: Tensor,
                spatial_shapes: Tensor, level_start_index: Tensor,
                valid_ratios: Tensor, reg_branches: nn.ModuleList,
                **kwargs) -> Tuple[Tensor, Tensor, Tensor]:
        """Forward with separate cls and loc intermediate outputs.

        Returns:
            tuple[Tensor, Tensor, Tensor]:
                - intermediate_cls: [num_layers, bs, num_queries, dim]
                - intermediate_loc: [num_layers, bs, num_queries, dim]
                - intermediate_reference_points:
                    [num_layers+1, bs, num_queries, 4]
        """
        intermediate_cls = []
        intermediate_loc = []
        intermediate_reference_points = [reference_points]

        for lid, layer in enumerate(self.layers):
            if reference_points.shape[-1] == 4:
                reference_points_input = \
                    reference_points[:, :, None] * torch.cat(
                        [valid_ratios, valid_ratios], -1)[:, None]
            else:
                assert reference_points.shape[-1] == 2
                reference_points_input = \
                    reference_points[:, :, None] * valid_ratios[:, None]

            query_sine_embed = coordinate_to_encoding(
                reference_points_input[:, :, 0, :],
                num_feats=self.embed_dims // 2)
            query_pos = self.ref_point_head(query_sine_embed)

            cls_state, loc_state = layer(
                query,
                query_pos=query_pos,
                value=value,
                key_padding_mask=key_padding_mask,
                self_attn_mask=self_attn_mask,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                reference_points=reference_points_input,
                **kwargs)

            # Next layer input uses spatially-refined state
            query = loc_state

            # Reference point refinement uses loc_state
            if reg_branches is not None:
                tmp = reg_branches[lid](loc_state)
                assert reference_points.shape[-1] == 4
                new_reference_points = tmp + inverse_sigmoid(
                    reference_points, eps=1e-3)
                new_reference_points = new_reference_points.sigmoid()
                reference_points = new_reference_points.detach()

            if self.return_intermediate:
                intermediate_cls.append(self.norm(cls_state))
                intermediate_loc.append(self.norm(loc_state))
                intermediate_reference_points.append(new_reference_points)

        if self.return_intermediate:
            return (torch.stack(intermediate_cls),
                    torch.stack(intermediate_loc),
                    torch.stack(intermediate_reference_points))

        return cls_state, loc_state, reference_points
