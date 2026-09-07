"""Driver wrapper around Noam's unmodified SVD-NO implementation.

No changes to singular-function nets, kernels, envelope, grids or quadrature.
The wrapper handles device placement, output format and the original auxiliary
loss. Known implementation quirks are retained under the user's instruction.
"""

import torch
from torch import nn


class SVDNOAdapter(nn.Module):
    def __init__(self, dataset, config, domain):
        super().__init__()
        if dataset.dimension == 1:
            from svd1d import SVD1d, MLP1D, LSTM1D
            cls = SVD1d
            networks = {'mlp':MLP1D, 'lstm':LSTM1D}
            if dataset.in_channels != 1:
                raise ValueError('The original SVD1d lift requires one physical input channel')
            grid_size = dataset.shape[0]
        elif dataset.dimension == 2:
            from svd2d import SVD2d, MLP2D
            cls, networks, grid_size = SVD2d, {'mlp':MLP2D}, dataset.shape
        else:
            raise ValueError('SVD-NO comparison is limited to 1D/2D')
        self.core = cls(in_channel=dataset.in_channels+dataset.dimension,
                        num_eigenfunc=config['rank'], H=config['hidden'],
                        N_H=config['hidden_layers'], lifting_dim=config['width'],
                        grid_range=config.get('grid_range', 1.), grid_size=grid_size,
                        kernel_layers=config.get('depth', 4), out_dim=dataset.out_channels,
                        mlp_type=networks[config.get('singular_net', 'mlp')], device='cpu')
        self.orthogonality_weight = config.get('orthogonality_weight', 1.)
        self._auxiliary_loss = None
        self.expected_unused_parameters = tuple('core.'+name for name, _ in self.core.named_parameters()
                                                if dataset.dimension == 1 and name.startswith('kernel.'))

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        # Original quadrature tensors are not buffers. The driver moves them
        # alongside the model, retaining their original values and definition.
        for name in ('full_x_grid', 'full_y_grid'):
            if hasattr(self.core, name):
                setattr(self.core, name, fn(getattr(self.core, name)))
        return self

    def forward(self, x, coordinates):
        # Original SVD-NO generates its own grid; leave it unchanged.
        output, gram_phi, gram_psi = self.core(x)
        if self.training:
            eye = torch.eye(gram_phi.shape[-1], device=x.device, dtype=gram_phi.dtype)
            self._auxiliary_loss = self.orthogonality_weight * (
                (gram_phi-eye).square().mean() + (gram_psi-eye).square().mean())
        else:
            self._auxiliary_loss = None
        return output.reshape(*x.shape[:-1], -1)

    def auxiliary_loss(self):
        if self._auxiliary_loss is None:
            raise RuntimeError('SVD-NO auxiliary loss requested without a training forward')
        return self._auxiliary_loss
