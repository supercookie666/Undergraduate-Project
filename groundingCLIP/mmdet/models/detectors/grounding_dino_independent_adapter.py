# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingDINO Independent with Adapter for better Novel class generalization.

This module replaces the Linear text projection with an Adapter module
that uses residual connections to preserve CLIP's semantic structure.
"""
import torch
import torch.nn as nn
from torch import Tensor

from mmdet.registry import MODELS
from .grounding_dino_independent import GroundingDINOIndependent


class TextProjectionAdapter(nn.Module):
    """Adapter module for text projection with residual connection.
    
    Instead of directly projecting from CLIP dim (512) to encoder dim (256),
    we use an adapter with residual connection to preserve CLIP's semantic
    structure, which is crucial for Novel class generalization.
    
    Architecture:
        input (512-d) → [residual branch] → (+) → projection → output (256-d)
                     ↓                        ↑
                adapter (bottleneck)   ───────┘
    
    The adapter learns to refine the CLIP embeddings while preserving the
    original semantic structure through the residual connection.
    
    Args:
        input_dim (int): Input dimension (CLIP hidden dim). Defaults to 512.
        output_dim (int): Output dimension (encoder dim). Defaults to 256.
        bottleneck_dim (int): Bottleneck dimension in adapter. Defaults to 64.
        adapter_scale (float): Initial scale for adapter output. 
            Small value ensures adapter starts as near-identity. Defaults to 0.1.
    """
    
    def __init__(
        self,
        input_dim: int = 512,
        output_dim: int = 256,
        bottleneck_dim: int = 64,
        adapter_scale: float = 0.1,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Adapter: down → activation → up
        # Preserves input dimension for residual connection
        self.adapter = nn.Sequential(
            nn.Linear(input_dim, bottleneck_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(bottleneck_dim, input_dim, bias=False),
        )
        
        # Learnable scale for adapter (starts small to act like identity)
        self.scale = nn.Parameter(torch.tensor(adapter_scale))
        
        # Final projection to output dimension (after residual)
        self.projection = nn.Linear(input_dim, output_dim, bias=True)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for stable training."""
        # Initialize adapter to small values
        for m in self.adapter.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # Initialize projection similar to original text_feat_map
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
    
    def forward(self, x: Tensor) -> Tensor:
        """Forward pass with residual adapter.
        
        Args:
            x: Input tensor of shape [..., input_dim]
            
        Returns:
            Tensor of shape [..., output_dim]
        """
        # Adapter with residual: x + scale * adapter(x)
        adapted = x + self.scale * self.adapter(x)
        
        # Project to output dimension
        output = self.projection(adapted)
        
        return output
    
    def extra_repr(self) -> str:
        return (f'input_dim={self.input_dim}, output_dim={self.output_dim}, '
                f'adapter_scale={self.scale.item():.4f}')


@MODELS.register_module()
class GroundingDINOIndependentAdapter(GroundingDINOIndependent):
    """GroundingDINO Independent with Adapter-based text projection.
    
    Key difference from GroundingDINOIndependent:
    - Uses TextProjectionAdapter instead of Linear for text_feat_map
    - Adapter preserves CLIP semantic structure through residual connection
    - Better generalization to Novel classes
    
    Args:
        adapter_bottleneck_dim (int): Bottleneck dimension for adapter.
            Defaults to 64.
        adapter_scale (float): Initial scale for adapter output.
            Defaults to 0.1.
        **kwargs: Arguments passed to GroundingDINOIndependent.
    
    Example:
        >>> model = dict(
        ...     type='GroundingDINOIndependentAdapter',
        ...     adapter_bottleneck_dim=64,
        ...     adapter_scale=0.1,
        ...     language_model=dict(
        ...         type='CLIPTextModelIndependent',
        ...         name='openai/clip-vit-base-patch32'),
        ...     bbox_head=dict(
        ...         type='GroundingDINOHeadIndependent',
        ...         contrastive_cfg=dict(log_scale='auto', bias=True)))
    """
    
    def __init__(
        self,
        *args,
        adapter_bottleneck_dim: int = 64,
        adapter_scale: float = 0.1,
        **kwargs
    ) -> None:
        self.adapter_bottleneck_dim = adapter_bottleneck_dim
        self.adapter_scale = adapter_scale
        super().__init__(*args, **kwargs)
    
    def _init_layers(self) -> None:
        """Initialize layers with Adapter-based text projection."""
        # Call grandparent's _init_layers (skip GroundingDINO's)
        # This avoids creating the original Linear text_feat_map
        super(GroundingDINOIndependent, self)._init_layers()
        
        # Standard visual modules
        self.level_embed = nn.Parameter(
            torch.Tensor(self.num_feature_levels, self.embed_dims))
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)
        
        # Text modules
        self.language_model = MODELS.build(self.language_model_cfg)
        
        # Replace Linear with Adapter!
        clip_hidden_dim = self.language_model.language_backbone.body.language_dim
        self.text_feat_map = TextProjectionAdapter(
            input_dim=clip_hidden_dim,  # 512 for CLIP-base
            output_dim=self.embed_dims,  # 256 for encoder
            bottleneck_dim=self.adapter_bottleneck_dim,
            adapter_scale=self.adapter_scale,
        )
    
    def init_weights(self) -> None:
        """Initialize weights (adapter initialized in its own class).
        
        We need to skip GroundingDINO's init_weights because it tries to
        initialize text_feat_map.bias which doesn't exist in our Adapter.
        """
        # Call DINO's init_weights (skip GroundingDINO's text_feat_map init)
        # GroundingDINO inherits from DINO
        from .dino import DINO
        DINO.init_weights(self)
        
        # Adapter already initialized in TextProjectionAdapter._init_weights()
        # No need to re-initialize text_feat_map

