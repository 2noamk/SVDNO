"""Matched adapters for the repository's baseline architectures."""

import torch
from torch import nn


class UNetAdapter(nn.Module):
    """Joint-trajectory U-Net; coordinates and targets match the SFO protocol.

    The supplied U-Net has four downsampling stages. GELU and the specified
    padding are explicit experiment settings, not hidden driver defaults.
    """
    def __init__(self, dataset, config, boundaries):
        super().__init__()
        from baselines.unet.unet import UNet1d, UNet2d
        if dataset.dimension not in (1, 2) or any(n % 16 for n in dataset.shape):
            raise ValueError('This U-Net adapter requires 1D/2D grids divisible by 16')
        self.dimension = dataset.dimension
        cls = UNet1d if self.dimension == 1 else UNet2d
        self.core = cls(dataset.in_channels + dataset.dimension, dataset.out_channels,
                        init_features=config.get('width', 32))
        activation = config.get('activation', 'gelu')
        if activation not in ('gelu', 'tanh'):
            raise ValueError('Unsupported U-Net activation')
        if activation == 'gelu':
            for parent in self.core.modules():
                for name, child in list(parent.named_children()):
                    if isinstance(child, nn.Tanh):
                        setattr(parent, name, nn.GELU())
        padding = 'circular' if all(b == 'periodic' for b in boundaries) else 'zeros'
        for child in self.core.modules():
            if isinstance(child, (nn.Conv1d, nn.Conv2d)) and any(child.padding):
                child.padding_mode = padding

    def forward(self, x, coordinates):
        grid = coordinates.unsqueeze(0).expand(x.shape[0], *coordinates.shape)
        z = torch.cat((x, grid), -1)
        # Original 1D forward converts channel-last input itself; 2D does not.
        out = self.core(z if self.dimension == 1 else z.movedim(-1, 1))
        return out.movedim(1, -1).contiguous()
