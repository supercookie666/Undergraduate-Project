# Copyright (c) OpenMMLab. All rights reserved.
"""GroundingDINO encoder variant without text self-attention or updates."""

from mmengine.model import ModuleList

from mmdet.models.utils.vlfuse_helper import \
    SingleScaleBiAttentionBlockNoTextUpdate
from .deformable_detr_layers import DeformableDetrTransformerEncoderLayer
from .grounding_dino_layers import (GroundingDinoTransformerEncoder,
                                    checkpoint_wrapper)


class GroundingDinoTransformerEncoder_NoTextSelfAttentionNoTextUpdate(
        GroundingDinoTransformerEncoder):
    """GroundingDINO encoder with text-preserving fusion blocks.

    This variant removes the encoder-side inter-class text transformer stack
    and keeps the fusion blocks from writing image-conditioned updates back to
    ``memory_text``.
    """

    def _init_layers(self) -> None:
        """Initialize encoder layers while preserving text features."""
        self.layers = ModuleList([
            DeformableDetrTransformerEncoderLayer(**self.layer_cfg)
            for _ in range(self.num_layers)
        ])
        self.text_layers = ModuleList()
        self.fusion_layers = ModuleList([
            SingleScaleBiAttentionBlockNoTextUpdate(**self.fusion_layer_cfg)
            for _ in range(self.num_layers)
        ])
        self.embed_dims = self.layers[0].embed_dims

        self._cp_layer_indices = set()
        if self._use_native_cp_config is None:
            self.use_native_cp = (checkpoint_wrapper is None)
        else:
            self.use_native_cp = self._use_native_cp_config

        if self.num_cp > 0:
            if self.use_native_cp:
                for i in range(self.num_cp):
                    self._cp_layer_indices.add(i)
                print('[GroundingDinoEncoderNoTextSA-NTU] Using PyTorch '
                      f'native checkpoint for {self.num_cp} layers')
            elif checkpoint_wrapper is not None:
                for i in range(self.num_cp):
                    self.layers[i] = checkpoint_wrapper(self.layers[i])
                    self.fusion_layers[i] = checkpoint_wrapper(
                        self.fusion_layers[i])
                print('[GroundingDinoEncoderNoTextSA-NTU] Using fairscale '
                      f'checkpoint_wrapper for {self.num_cp} layers')
            else:
                raise NotImplementedError(
                    'Gradient checkpointing requires either PyTorch 2.0+ '
                    '(use_native_cp=True) or fairscale package. '
                    'Install fairscale: pip install fairscale')
