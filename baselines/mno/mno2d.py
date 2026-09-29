import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.append('/u/noamkoren/SVDNO/')

from svd2d import MLP2D, compute_gram_matrix_2d, KernelOperator2D

"""The full model"""
class MNO2d(nn.Module):
    def __init__(self, in_channel, num_eigenfunc, H, N_H, lifting_dim, grid_range, grid_size, 
                 kernel_layers=4, out_dim=1, mlp_type=None, device='cuda'):
        super(MNO2d, self).__init__()
        """
        SVD network generalized to 2D input grids
        """
        self.device = device
        
        self.grid_range = grid_range  # assume square domain [0, grid_range]^2
        self.n, self.m = grid_size if isinstance(grid_size, tuple) else (grid_size, grid_size)

        self.full_x_grid = torch.linspace(0, grid_range, self.n)
        self.full_y_grid = torch.linspace(0, grid_range, self.m)

        if torch.cuda.is_available() and device == 'cuda':
            self.full_x_grid = self.full_x_grid.to(device)
            self.full_y_grid = self.full_y_grid.to(device)


        # Φgenerator
        self.mlp_phi = MLP2D(in_channel, lifting_dim, num_eigenfunc, H, N_H)

        self.kernel = KernelOperator2D(lifting_dim, num_eigenfunc)
        self.kernel_layers = kernel_layers
        
        self.lift = nn.Linear(in_channel, lifting_dim)
        self.fc1 = nn.Linear(lifting_dim, 2 * lifting_dim)
        self.fc2 = nn.Linear(2 * lifting_dim, out_dim)

    def forward(self, a):
        # a: (b, n, m, 1)
        grid = self.get_grid(a.shape, a.device)  # (b, n, m, 2)
        z = torch.cat((a, grid), dim=-1)         # (b, n, m, in_channel)

        # Lift to latent space
        v = self.lift(z).permute(0, 3, 1, 2)     # (b, d, n, m)

        # Construct left eigenfunctions (phi)
        phi_t, sigma_phi, mu_phi = self.mlp_phi(z)  # (b, d, l, n, m)
        gramm_phi = compute_gram_matrix_2d(phi_t, self.full_x_grid, self.full_y_grid)
        phi = phi_t.permute(0, 2, 1, 3, 4)  # (b, l, d, n, m)

        # Repeated kernel operator layers
        for _ in range(self.kernel_layers):
            v = self.kernel(v, phi, phi_t, self.full_x_grid, self.full_y_grid)

        # Final projection
        v = v.permute(0, 2, 3, 1)  # (b, n, m, d)
        v = F.softplus(self.fc1(v))
        output = self.fc2(v)      # (b, n, m, 1)

        return output, gramm_phi, gramm_phi

    def get_grid(self, shape, device): 
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        
        gridx = torch.linspace(0, 3, size_x, dtype=torch.float32, device=device)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat(batchsize, 1, size_y, 1)

        gridy = torch.linspace(0, 3, size_y, dtype=torch.float32, device=device)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat(batchsize, size_x, 1, 1)

        grid = torch.cat((gridx, gridy), dim=-1)
        return grid
