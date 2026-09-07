"""Common-runner adapter for the original MambaGalerkin architecture."""

import torch
from torch import nn


def model_options(dataset, config):
    return dict(node_feats=dataset.in_channels, pos_dim=dataset.dimension,
                n_targets=dataset.out_channels, n_hidden=config['width'],
                num_encoder_layers=config.get('depth', 4), n_head=4,
                dim_feedforward=config['width'], attention_type='mamba',
                xavier_init=.01, diagonal_weight=.01, symmetric_init=False,
                layer_norm=False, attn_norm=True, norm_eps=1e-7, batch_norm=False,
                return_attn_weight=False, return_latent=False, decoder_type='ifft2',
                spacial_dim=dataset.dimension, spacial_fc=True, downscaler_size=None,
                upscaler_size=None, freq_dim=config.get('decoder_width', 16),
                num_regressor_layers=config.get('decoder_depth', 2),
                fourier_modes=config.get('modes', 12), regressor_activation='silu',
                last_activation=True, dropout=0., downscaler_dropout=0.,
                upscaler_dropout=0., ffn_dropout=0., encoder_dropout=0.,
                decoder_dropout=0., debug=False, ssm_d_state=config.get('state_size', 16),
                ssm_ratio=2., ssm_rank_ratio=2., forward_type='v2')


class MambaGalerkinAdapter(nn.Module):
    def __init__(self, dataset, config):
        super().__init__()
        from .vendor.mamba_galerkin.model_mamba import FourierTransformerNew
        if dataset.dimension not in (1, 2):
            raise ValueError('MambaGalerkin comparison supports 1D/2D')
        if dataset.dimension == 2 and dataset.shape[0] != dataset.shape[1]:
            raise ValueError('Original MambaGalerkin decoder requires square grids; shear is excluded')
        self.core = FourierTransformerNew(**model_options(dataset, config))

    def forward(self, x, coordinates):
        shape = x.shape
        grid = coordinates.to(x).flatten(0, -2).unsqueeze(0).expand(len(x), -1, -1)
        return self.core(x.flatten(1, -2), pos=grid).reshape(*shape[:-1], -1)
