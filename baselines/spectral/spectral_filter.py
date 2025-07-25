import os
import sys
import time
import torch
import scipy.io
import numpy as np
import pandas as pd
import torch.nn.functional as F
import matplotlib.pyplot as plt


from timeit import default_timer
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from  scipy.linalg import largest_eigh

from torch.nn.parameter import Parameter
from timeit import default_timer


import sys
sys.path.append('/u/noamkoren/SVDNO/')
sys.path.append('/home/noam.koren/multiTS/PDE/neural_operator/svd_op/')
from utils import LpLoss, MaxError

"""
given a pde with intial contions a and ouptut u
we want to learn a mapping a to u
we use a spectral filter to learn this mapping
we assume, ther exist a spectral filtering phi such that the connection between them is linear:
u = M*phi(a)
"""

def get_filters(spectral_history_length: int, num_filters: int = 24, grid_points: int = 100):
    num_filters = min(num_filters, spectral_history_length)
    i = np.arange(1, spectral_history_length + 1)
    i_plus_j = i[None] + i[:, None]
    Z = 2 / (i_plus_j**3 - i_plus_j)
    Z = np.float64(Z)
    evals, evecs = largest_eigh(Z)
    return evecs[::-1, -num_filters:] * (evals[-num_filters:] ** 0.25)


"""The kernel operator class, maps v_{t} to v_{t+1}"""
class KernelOperator1D(nn.Module):
    def __init__(self, lifting_dim, num_eigenfunc):
        """
        The kernel operator. Maps v_{t} to v_{t+1}.
        Has hyperparameters
        lifting_dim  - the latent dimensionality
        num_eigenfunc   - the number of eigenfunctions
        """
        super(KernelOperator1D, self).__init__()

        # linear transform
        self.w_lin = nn.Linear(lifting_dim, lifting_dim)
        
        # kernel parameterisation
        self.M = Parameter(torch.randn(num_eigenfunc, num_eigenfunc))
        # self.singular_vals.requires_grad = True
        
    def forward(self, v_t, spectral_filter):
        # First calculate inner product of phi * v_t 
        # construct integrand-tensor  
        # v_t = (batch_size = b, lifting_dim = d, grid_size = n)
        # spectral_filter = (batch_size = b, num_eigenfunc = l, lifting_dim = d, grid_size = n)
        # spectral_v = (batch_size = b, num_eigenfunc = l, grid_size = n)
        # multiply for fixed b, n: v_t[b,:,n] with dim d, phi[b,:,:,n] with dim l, 
        # outer product: phi[b,:,n] * v_t[b,:,n] - has dim: bln
        spectral_v = torch.einsum('bld,bdn->bln', spectral_filter, v_t)     
        kernel = torch.einsum('bll,bln->bdn', self.M, spectral_v)      
        
        # Do final non-linearity to find full kernel operation
        output = F.gelu((self.w_lin(v_t.permute(0,2,1))).permute(0,2,1) + kernel)

        return output


"""The full model"""
class spectral_filter(nn.Module):
    def __init__(self, in_channel, num_eigenfunc, H, N_H, lifting_dim, grid_range, grid_size, 
                 kernel_layers=4, out_dim=0, mlp_type=MLP1D, device='cuda'):
        super(spectral_filter, self).__init__()

        # Φ spectral filter
        self.phi = get_filters(, num_eigenfunc)
        
        # M is the linear mapping from the spectral filter to the output
        self.mlp = mlp_type(in_channel, num_eigenfunc, H, N_H, lifting_dim, device=device)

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

        for _ in range(self.kernel_layers):
            v = self.kernel(v, self.phi, domain)

        # permute for final projections
        v = v.permute(0,2,1)
        # final projecting function
        v = self.fc1(v)
        v = F.softplus(v)
        output = self.fc2(v)

        return output

    def get_grid(self, shape, device):
            # The grid of the solution
            batchsize, size_x = shape[0], shape[1]
            gridx = torch.tensor(np.linspace(0, self.grid_range, size_x), dtype=torch.float)
            gridx = gridx.reshape(1, size_x, 1).repeat([batchsize, 1, 1])
            return gridx.to(device)

