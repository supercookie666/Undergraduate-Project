# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingCLIPv3 simple raw-CLIP transformer layers."""

from copy import deepcopy
from typing import Optional

import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks import DropPath
from mmcv.cnn.bricks.transformer import FFN, MultiheadAttention
from mmcv.ops import MultiScaleDeformableAttention
from mmengine.model import ModuleList
from torch import Tensor

from .deformable_detr_layers import (
    DeformableDetrTransformerDecoderLayer, DeformableDetrTransformerEncoder,
    DeformableDetrTransformerEncoderLayer)
from .dino_layers import DinoTransformerDecoder
from .grounding_dino_layers import checkpoint_wrapper
from .utils import MLP
from ...utils.vlfuse_helper import BiMultiHeadAttentionNoTextUpdate


class RawClipTextCrossAttention(nn.Module):
    """Cross-attend detector queries to frozen raw CLIP text features."""

    def __init__(self,
                 query_dim: int = 256,
                 clip_dim: int = 768,
                 num_heads: int = 8,
                 dropout: float = 0.) -> None:
        super().__init__()
        self.query_proj = nn.Linear(query_dim, clip_dim, bias=False)
        self.attn = nn.MultiheadAttention(
            clip_dim, num_heads, dropout=dropout, batch_first=True)
        self.out_proj = nn.Linear(clip_dim, query_dim, bias=False)

    def forward(self,
                query: Tensor,
                memory_text: Tensor,
                query_pos: Optional[Tensor] = None,
                text_attention_mask: Optional[Tensor] = None) -> Tensor:
        """Apply CLIP-space text cross-attention and return detector-space."""
        attn_query = query if query_pos is None else query + query_pos
        attn_query = self.query_proj(attn_query)
        attn_output, _ = self.attn(
            attn_query,
            memory_text,
            memory_text,
            key_padding_mask=text_attention_mask,
            need_weights=False)
        return query + self.out_proj(attn_output)


class RawClipVisualFusionBlock(nn.Module):
    """Inject raw CLIP text features into visual tokens only."""

    def __init__(self,
                 query_dim: int = 256,
                 clip_dim: int = 768,
                 embed_dim: int = 1024,
                 num_heads: int = 8,
                 dropout: float = 0.,
                 drop_path: float = 0.,
                 init_values: float = 1e-4,
                 norm_cfg: Optional[dict] = None) -> None:
        del norm_cfg
        super().__init__()
        self.layer_norm_v = nn.LayerNorm(query_dim)
        self.layer_norm_l = nn.LayerNorm(clip_dim)
        self.attn = BiMultiHeadAttentionNoTextUpdate(
            v_dim=query_dim,
            l_dim=clip_dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout)
        self.drop_path = DropPath(
            drop_path) if drop_path > 0. else nn.Identity()
        self.gamma_v = nn.Parameter(
            init_values * torch.ones(query_dim), requires_grad=True)

    def forward(self,
                visual_feature: Tensor,
                memory_text: Tensor,
                query_pos: Optional[Tensor] = None,
                text_attention_mask: Optional[Tensor] = None) -> Tensor:
        """Fuse raw CLIP text into visual tokens and keep text untouched."""
        visual_ln = self.layer_norm_v(
            visual_feature if query_pos is None else visual_feature + query_pos)
        text_ln = self.layer_norm_l(memory_text)
        delta_v = self.attn(
            visual_ln,
            text_ln,
            attention_mask_l=text_attention_mask)
        return visual_ln + self.drop_path(self.gamma_v * delta_v)


class RawClipVisualClipSpaceFusionBlock(RawClipVisualFusionBlock):
    """Fuse visual tokens with raw text directly in CLIP space."""

    def __init__(self,
                 query_dim: int = 256,
                 clip_dim: int = 768,
                 num_heads: int = 8,
                 dropout: float = 0.,
                 drop_path: float = 0.,
                 init_values: float = 1e-4,
                 norm_cfg: Optional[dict] = None) -> None:
        super().__init__(
            query_dim=query_dim,
            clip_dim=clip_dim,
            embed_dim=clip_dim,
            num_heads=num_heads,
            dropout=dropout,
            drop_path=drop_path,
            init_values=init_values,
            norm_cfg=norm_cfg)


class GroundingDinoTransformerDecoderLayerV3Simple(
        DeformableDetrTransformerDecoderLayer):
    """GroundingDINO decoder layer with raw-CLIP text cross-attention."""

    def __init__(self,
                 clip_dim: int = 768,
                 cross_attn_text_cfg: Optional[dict] = None,
                 **kwargs) -> None:
        self.clip_dim = clip_dim
        self.cross_attn_text_cfg = deepcopy(cross_attn_text_cfg or dict(
            num_heads=8, dropout=0.0))
        super().__init__(**kwargs)

    def _init_layers(self) -> None:
        """Initialize self-attn, raw-CLIP text attn, image attn and FFN."""
        self.self_attn = MultiheadAttention(**self.self_attn_cfg)
        self.cross_attn_text = RawClipTextCrossAttention(
            query_dim=self.self_attn.embed_dims,
            clip_dim=self.clip_dim,
            num_heads=self.cross_attn_text_cfg.get("num_heads", 8),
            dropout=self.cross_attn_text_cfg.get("dropout", 0.0))
        self.cross_attn = MultiScaleDeformableAttention(**self.cross_attn_cfg)
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FFN(**self.ffn_cfg)
        self.norms = ModuleList([
            build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(4)
        ])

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
                **kwargs) -> Tensor:
        """Forward pass with 256d detector stream and 768d text adapter."""
        query = self.self_attn(
            query=query,
            key=query,
            value=query,
            query_pos=query_pos,
            key_pos=query_pos,
            attn_mask=self_attn_mask,
            **kwargs)
        query = self.norms[0](query)

        query = self.cross_attn_text(
            query=query,
            memory_text=memory_text,
            query_pos=query_pos,
            text_attention_mask=text_attention_mask)
        query = self.norms[1](query)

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
        query = self.ffn(query)
        query = self.norms[3](query)
        return query


class GroundingDinoTransformerDecoderV3Simple(DinoTransformerDecoder):
    """GroundingDINO decoder that swaps in the raw-CLIP text adapter."""

    def __init__(self, clip_dim: int = 768, **kwargs) -> None:
        self.clip_dim = clip_dim
        super().__init__(**kwargs)

    def _init_layers(self) -> None:
        """Build decoder layers with the raw-CLIP text adapter."""
        layer_cfg = deepcopy(self.layer_cfg)
        layer_cfg["clip_dim"] = self.clip_dim
        self.layers = ModuleList([
            GroundingDinoTransformerDecoderLayerV3Simple(**layer_cfg)
            for _ in range(self.num_layers)
        ])
        self.embed_dims = self.layers[0].embed_dims
        if self.post_norm_cfg is not None:
            raise ValueError(f"There is no post_norm in {self._get_name()}")
        self.ref_point_head = MLP(self.embed_dims * 2, self.embed_dims,
                                  self.embed_dims, 2)
        self.norm = nn.LayerNorm(self.embed_dims)


class GroundingDinoTransformerEncoderV3Simple(DeformableDetrTransformerEncoder):
    """Encoder with optional raw-CLIP text-to-image fusion only."""

    def __init__(self,
                 clip_dim: int = 768,
                 text_layer_cfg: Optional[dict] = None,
                 fusion_layer_cfg: Optional[dict] = None,
                 cross_attn_text_cfg: Optional[dict] = None,
                 use_text_to_image_fusion: bool = False,
                 raw_clip_fusion_mode: str = "shared",
                 fusion_norm_cfg: Optional[dict] = None,
                 use_native_cp: Optional[bool] = None,
                 **kwargs) -> None:
        self.clip_dim = clip_dim
        self.text_layer_cfg = text_layer_cfg
        self.fusion_layer_cfg = fusion_layer_cfg
        self.cross_attn_text_cfg = deepcopy(cross_attn_text_cfg or {})
        self.use_text_to_image_fusion = use_text_to_image_fusion
        self.raw_clip_fusion_mode = raw_clip_fusion_mode
        self.fusion_norm_cfg = deepcopy(fusion_norm_cfg or dict(type="LN"))
        self._use_native_cp_config = use_native_cp
        super().__init__(**kwargs)

    def _init_layers(self) -> None:
        """Initialize encoder layers and optional visual fusion blocks."""
        self.layers = ModuleList([
            DeformableDetrTransformerEncoderLayer(**self.layer_cfg)
            for _ in range(self.num_layers)
        ])
        self.embed_dims = self.layers[0].embed_dims
        self.fusion_layers = ModuleList()
        if self.use_text_to_image_fusion:
            fusion_cfg = deepcopy(self.cross_attn_text_cfg)
            if self.fusion_layer_cfg is not None:
                fusion_cfg.setdefault(
                    "embed_dim", self.fusion_layer_cfg.get("embed_dim", 1024))
                fusion_cfg.setdefault(
                    "num_heads", self.fusion_layer_cfg.get("num_heads", 8))
                fusion_cfg.setdefault(
                    "dropout", self.fusion_layer_cfg.get("dropout", 0.0))
                fusion_cfg.setdefault(
                    "drop_path", self.fusion_layer_cfg.get("drop_path", 0.0))
                fusion_cfg.setdefault(
                    "init_values",
                    self.fusion_layer_cfg.get("init_values", 1e-4))
            if self.raw_clip_fusion_mode == "shared":
                fusion_block = RawClipVisualFusionBlock
                fusion_kwargs = dict(
                    embed_dim=fusion_cfg.get("embed_dim", 1024))
            elif self.raw_clip_fusion_mode == "clip":
                fusion_block = RawClipVisualClipSpaceFusionBlock
                fusion_kwargs = {}
            else:
                raise ValueError(
                    "raw_clip_fusion_mode must be either 'shared' or "
                    f"'clip', but got {self.raw_clip_fusion_mode!r}")
            self.fusion_layers = ModuleList([
                fusion_block(
                    query_dim=self.embed_dims,
                    clip_dim=self.clip_dim,
                    num_heads=fusion_cfg.get("num_heads", 8),
                    dropout=fusion_cfg.get("dropout", 0.0),
                    drop_path=fusion_cfg.get("drop_path", 0.0),
                    init_values=fusion_cfg.get("init_values", 1e-4),
                    **fusion_kwargs,
                    norm_cfg=self.fusion_norm_cfg) for _ in range(self.num_layers)
            ])

        self._cp_layer_indices = set()
        if self._use_native_cp_config is None:
            self.use_native_cp = (checkpoint_wrapper is None)
        else:
            self.use_native_cp = self._use_native_cp_config

        if self.num_cp > 0:
            if self.use_native_cp:
                for i in range(self.num_cp):
                    self._cp_layer_indices.add(i)
            elif checkpoint_wrapper is not None:
                for i in range(self.num_cp):
                    self.layers[i] = checkpoint_wrapper(self.layers[i])
                    if self.fusion_layers:
                        self.fusion_layers[i] = checkpoint_wrapper(
                            self.fusion_layers[i])
            else:
                raise NotImplementedError(
                    "Gradient checkpointing requires either PyTorch 2.0+ "
                    "(use_native_cp=True) or fairscale package. "
                    "Install fairscale: pip install fairscale")

    def forward(self,
                query: Tensor,
                query_pos: Tensor,
                key_padding_mask: Tensor,
                spatial_shapes: Tensor,
                level_start_index: Tensor,
                valid_ratios: Tensor,
                memory_text: Tensor = None,
                fusion_memory_text: Tensor = None,
                text_attention_mask: Tensor = None,
                **kwargs):
        """Update image features while keeping decoder text features intact."""
        del kwargs
        output = query
        reference_points = self.get_encoder_reference_points(
            spatial_shapes, valid_ratios, device=query.device)
        fusion_memory_text = (
            memory_text if fusion_memory_text is None else fusion_memory_text)

        if self.fusion_layers and fusion_memory_text is None:
            raise ValueError("fusion_memory_text must be provided when "
                             "use_text_to_image_fusion=True")

        for layer_id, layer in enumerate(self.layers):
            use_cp = self.use_native_cp and layer_id in self._cp_layer_indices

            if self.fusion_layers:
                if use_cp:
                    def fusion_forward(visual_feat,
                                       raw_text,
                                       fusion_layer=self.fusion_layers[layer_id],
                                       visual_pos=query_pos,
                                       text_mask=text_attention_mask):
                        return fusion_layer(
                            visual_feature=visual_feat,
                            memory_text=raw_text,
                            query_pos=visual_pos,
                            text_attention_mask=text_mask)

                    output = torch_checkpoint.checkpoint(
                        fusion_forward,
                        output,
                        fusion_memory_text,
                        use_reentrant=False)
                else:
                    output = self.fusion_layers[layer_id](
                        visual_feature=output,
                        memory_text=fusion_memory_text,
                        query_pos=query_pos,
                        text_attention_mask=text_attention_mask)

            if use_cp:
                def encoder_forward(query_feat,
                                    enc_layer=layer,
                                    pos_feat=query_pos,
                                    ref_points=reference_points,
                                    shapes=spatial_shapes,
                                    start_index=level_start_index,
                                    pad_mask=key_padding_mask):
                    return enc_layer(
                        query=query_feat,
                        query_pos=pos_feat,
                        reference_points=ref_points,
                        spatial_shapes=shapes,
                        level_start_index=start_index,
                        key_padding_mask=pad_mask)

                output = torch_checkpoint.checkpoint(
                    encoder_forward, output, use_reentrant=False)
            else:
                output = layer(
                    query=output,
                    query_pos=query_pos,
                    reference_points=reference_points,
                    spatial_shapes=spatial_shapes,
                    level_start_index=level_start_index,
                    key_padding_mask=key_padding_mask)
        return output, memory_text
