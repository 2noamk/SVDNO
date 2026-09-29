import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
sys.path.append('/u/noamkoren/SVDNO/')

from svd1d import MLP1D, compute_gram_matrix_1d, KernelOperator1D

class MNO1d(nn.Module):
    def __init__(self, in_channel, num_eigenfunc, H, N_H, lifting_dim, grid_range, grid_size, 
                 kernel_layers=4, out_dim=0, mlp_type=None, device='cuda'):
        super(MNO1d, self).__init__()

        self.grid_range = grid_range 
        self.full_x_grid = torch.linspace(0, grid_range, grid_size).to(device)
      
        # Φ generator
        self.mlp_phi = MLP1D(in_channel, lifting_dim, num_eigenfunc, H, N_H)

        self.kernel  = KernelOperator1D(lifting_dim, num_eigenfunc)
        self.kernel_layers = kernel_layers
        
        self.lift  = nn.Linear(2, lifting_dim) # input channel is 2: (x, a(x))
        self.fc1 = nn.Linear(lifting_dim, 2*lifting_dim)
        self.fc2 = nn.Linear(2*lifting_dim, out_dim)

    def forward(self, a, x_res=100, ax_res=100, n_sigma=2):
        # a = (batch_size, grid_size, 1)
        grid = self.get_grid(a.shape, a.device)
        # grid = (batch_size, grid_size, 1)
        z = torch.cat((a, grid), dim=-1)
        # z = (batch_size, grid_size, 2) (2: (a(x), x))
        
        domain = z[...,1]
        # domain = (batch_size, grid_size)
        
        # lift input to construct v
        v = torch.einsum('...ij->...ji', self.lift(z))
        # v = (batch_size = b, lifting_dim = d, grid_size = n)
        
        # constructing the eigenfunctions
        phi_t, sigma_phi, mu_phi  = (self.mlp_phi(z)) 
        # phi_t = batch_size, lifting_dim, num_eigenfunc, grid_size
        # לשכפל בכמות הבאצ׳ים
        
        gramm_phi = compute_gram_matrix_1d(phi_t, self.full_x_grid)
        # gramm_phi = (batch_size = b, num_eigenfunc = l, num_eigenfunc = l)
        
       
        phi = torch.einsum('bdln->bldn', phi_t)
        # phi = (batch_size = b, num_eigenfunc = l, lifting_dim = d, grid_size = n)
        

        for _ in range(self.kernel_layers):
            v = self.kernel(v, phi, phi_t, domain)

        # permute for final projections
        v = v.permute(0,2,1)
        # final projecting function
        v = self.fc1(v)
        v = F.softplus(v)
        output = self.fc2(v)

        return output, gramm_phi, gramm_phi

    def get_grid(self, shape, device):
            # The grid of the solution
            batchsize, size_x = shape[0], shape[1]
            gridx = torch.tensor(np.linspace(0, self.grid_range, size_x), dtype=torch.float)
            gridx = gridx.reshape(1, size_x, 1).repeat([batchsize, 1, 1])
            return gridx.to(device)

