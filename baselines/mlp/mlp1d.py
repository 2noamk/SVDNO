import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


from torch.nn.parameter import Parameter
from timeit import default_timer


import sys
sys.path.append('/u/noamkoren/SVDNO/')


"""The kernel operator class, maps v_{t} to v_{t+1}"""
class KernelOperator1D(nn.Module):
    def __init__(self, lifting_dim, grid_size=1024):
        """
        The kernel operator. Maps v_{t} to v_{t+1}.
        Has hyperparameters
        lifting_dim  - the latent dimensionality
        """
        super(KernelOperator1D, self).__init__()

        # linear transform
        self.w_lin = nn.Linear(lifting_dim, lifting_dim)
        
        # kernel parameterisation
        self.kernel = Parameter(torch.randn(lifting_dim, lifting_dim, grid_size, grid_size))
        # self.singular_vals.requires_grad = True
        
    def forward(self, v_t, domain):
        # First calculate inner product of phi * v_t 
        # construct integrand-tensor  
        # v_t = (batch_size = b, lifting_dim = d, grid_size = n)
        # kernel = (lifting_dim = d, lifting_dim = d, grid_size = n, grid_size = n)
        # integrand = (batch_size = b, lifting_dim = d, grid_size = n, grid_size = n)
        integrand = torch.einsum('dlnm,bln->bdnm', self.kernel, v_t)        
        
        # construct domain-of-integration tensor
        # torch.ones_like(integrand) - a matrix of ones with integrand dimention
        # domain = (batch_size = b, grid_size = n)
        integration_domain = torch.einsum('bn, bdnm->bdnm', domain, torch.ones_like(integrand))
        
        # performs integration using the trapezoidal rule along the grid dim, dim 2, n, (start at dim 0).
        # v_new = (batch_size = b, lifting_dim = d, grid_size = n)
        v_new = torch.trapz(integrand, integration_domain, dim=2)
        
        
        # Do final non-linearity to find full kernel operation
        output = F.gelu((self.w_lin(v_t.permute(0,2,1))).permute(0,2,1) + v_new)

        return output


"""The full model"""
class MLP1d(nn.Module):
    def __init__(self, lifting_dim, grid_range, grid_size, 
                 kernel_layers=4, out_dim=1, device='cuda'):
        super(MLP1d, self).__init__()

        self.grid_range = grid_range 
        self.full_x_grid = torch.linspace(0, grid_range, grid_size).to(device)
      

        self.kernel  = KernelOperator1D(lifting_dim, grid_size)
        self.kernel_layers = kernel_layers
        
        self.lift  = nn.Linear(2, lifting_dim) # input channel is 2: (x, a(x))
        self.fc1 = nn.Linear(lifting_dim, 2*lifting_dim)
        self.fc2 = nn.Linear(2*lifting_dim, out_dim)

    def forward(self, a, grid=None):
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
            v = self.kernel(v, domain)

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

