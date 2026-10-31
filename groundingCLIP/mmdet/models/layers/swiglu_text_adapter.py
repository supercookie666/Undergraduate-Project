# Copyright (c) OpenMMLab. All rights reserved.
"""SwiGLU text projection adapters for GroundingCLIP."""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class SwiGLUFFN(nn.Module):
    """SwiGLU FFN block used as a lightweight text adapter.

    Args:
        input_dim (int): Input feature dimension.
        output_dim (int): Output feature dimension.
        expansion (int): Expansion ratio for the combined gate/value
            projection. Defaults to 4.
    """

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 expansion: int = 4) -> None:
        super().__init__()
        if expansion <= 0:
            raise ValueError("expansion must be positive")

        hidden_twice = expansion * output_dim
        if hidden_twice % 2 != 0:
            raise ValueError(
                "expansion * output_dim must be divisible by 2")

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.expansion = expansion
        self.hidden_dim = hidden_twice // 2

        self.w12 = nn.Linear(input_dim, hidden_twice)
        self.w3 = nn.Linear(self.hidden_dim, output_dim)
        self.init_weights()

    def init_weights(self) -> None:
        """Initialize with a zero output projection for residual stability."""
        nn.init.xavier_uniform_(self.w12.weight)
        nn.init.zeros_(self.w12.bias)
        nn.init.zeros_(self.w3.weight)
        nn.init.zeros_(self.w3.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Forward SwiGLU transformation."""
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)

    def extra_repr(self) -> str:
        return (f"input_dim={self.input_dim}, "
                f"output_dim={self.output_dim}, "
                f"expansion={self.expansion}")


class ResidualSwiGLUTextMap(nn.Module):
    """Linear text projection followed by a zero-init residual SwiGLU block.

    This preserves the initial behavior of the existing linear
    ``text_feat_map`` while allowing the detector to learn a nonlinear
    text-space refinement.
    """

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 expansion: int = 4) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.expansion = expansion

        self.proj = nn.Linear(input_dim, output_dim)
        self.adapter = SwiGLUFFN(output_dim, output_dim, expansion)
        self.init_weights()

    def init_weights(self) -> None:
        """Initialize the base projection like the legacy text feature map."""
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Project CLIP text features and apply residual SwiGLU refinement."""
        projected = self.proj(x)
        return projected + self.adapter(projected)

    def extra_repr(self) -> str:
        return (f"input_dim={self.input_dim}, "
                f"output_dim={self.output_dim}, "
                f"expansion={self.expansion}")
