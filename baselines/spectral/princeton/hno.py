import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from torch.nn.parameter import Parameter
from timeit import default_timer


import sys
sys.path.append('/u/noamkoren/SVDNO/')

import torch
import copy

def get_eigenfunctions(gridx: torch.Tensor, num_eigenfunc=4):
    """
    Computes the top `num_eigenfunc` eigenfunctions of the Hankel operator
    with kernel h(x, y) = 1 / (x + y + 1), discretized over gridx.
    
    Args:
        gridx (torch.Tensor): 1D tensor of shape (n,) representing grid points.
        num_eigenfunc (int): Number of eigenfunctions to return.

    Returns:
        eigvals_sorted (torch.Tensor): Top `num_eigenfunc` eigenvalues.
        eigvecs_sorted (torch.Tensor): Corresponding eigenfunctions (shape: [n, num_eigenfunc])
    """
    dx = gridx[1] - gridx[0]

    # Build Hankel matrix: H_ij = 1 / (x_i + x_j + 1) * dx
    gridx_mat = gridx.unsqueeze(0) + gridx.unsqueeze(1) + 1  # shape: (n, n)
    H = (1.0 / gridx_mat) * dx  # shape: (n, n), still torch

    # Compute eigenvalues and eigenvectors
    eigvals, eigvecs = torch.linalg.eigh(H)  # Already returns tensors

    # Sort by absolute eigenvalue descending
    indices = torch.argsort(eigvals.abs(), descending=True)
    eigvals_sorted = eigvals[indices]
    eigvecs_sorted = eigvecs[:, indices]

    return eigvals_sorted[:num_eigenfunc], eigvecs_sorted[:, :num_eigenfunc]

def get_filter(theta, eigenfunctions):
    """
    Generate spectral filters based on the eigenfunctions and theta.
    :param theta: Tensor of shape (k,) - learnable weights for each frequency mode
    :param eigenfunctions: Tensor of shape (n, k) - eigenfunctions
    :return: Tensor of shape (n, 1) - spectral filters
    """
    # Ensure theta is a column vector
    theta = theta[:, None]  # shape: (k, 1)

    # Compute the spectral filter as a linear combination of eigenfunctions
    spectral_filter = torch.matmul(eigenfunctions, theta)  # shape: (n, 1)

    return spectral_filter.squeeze()  # shape: (n,)
 
"""The kernel operator class, maps v_{t} to v_{t+1}"""
class KernelOperator1D(nn.Module):
    def __init__(self, lifting_dim, num_eigenfunc, eigenfunctions):
        """
        The kernel operator. Maps v_{t} to v_{t+1}.
        Has hyperparameters
        lifting_dim  - the latent dimensionality
        num_eigenfunc   - the number of eigenfunctions
        """
        super(KernelOperator1D, self).__init__()

        self.eigenfunctions = eigenfunctions  # shape: (n, k)
        # linear transform
        self.w_lin = nn.Linear(lifting_dim, lifting_dim)
        
        self.theta_x = Parameter(torch.randn(num_eigenfunc))
        self.theta_y = Parameter(torch.randn(num_eigenfunc))
        
    
    def forward(self, v_t, domain):
        self.filter_x = get_filter(self.theta_x, self.eigenfunctions)
        self.filter_y = get_filter(self.theta_y, self.eigenfunctions)
        
        # First calculate inner product of filter_y * v_t 
        # construct integrand-tensor  
        # v_t = (batch_size = b, lifting_dim = d, grid_size = n)
        # filter_y = (grid_size = n)
        # integrand = (batch_size = b, lifting_dim = d, grid_size = n)
        # dot multiply for fixed b, d: v_t[b,d,:] * filter_y[b,:], i,e; integrand[b, d, i] = v_t[b, d, i] * filter_y[i]
        # outer product: integrand has dim: bdn
        integrand = torch.einsum('n,bdn->bdn', self.filter_y, v_t)        
        
        # construct domain-of-integration tensor
        # torch.ones_like(integrand) - a matrix of ones with integrand dimention
        # domain = (batch_size = b, grid_size = n)
        # The value from domain[b, n] is replicated along the d dimension, 
        # so every element in the slice integration_domain[b, :, n] equals domain[b, n].
        integration_domain = torch.einsum('bn, bdn->bdn', domain, torch.ones_like(integrand))
        
        # performs integration using the trapezoidal rule along the grid dim, dim 2, n, (start at dim 0).
        # integral = (batch_size = b, d)
        integral = torch.trapz(integrand, integration_domain, dim=-1)
        
        # calculate sat the end by psi 
        # psi = (batch_size = b, lifting_dim = d, num_eigenfunc = l, grid_size = n)
        # spectral_kernel = (batch_size = b, lifting_dim = d, grid_size = n)
        spectral_kernel = torch.einsum('n, bd->bdn', self.filter_x, integral)
        
        # Do final non-linearity to find full kernel operation
        output = F.gelu((self.w_lin(v_t.permute(0,2,1))).permute(0,2,1) + spectral_kernel)

        return output
    
"""The full model"""
class HNO1d(nn.Module):
    def __init__(self, num_eigenfunctions=4, lifting_dim=64, grid_range=1, grid_size=1, 
                 num_kernel_layers=4, out_dim=1, device='cuda'):
        super(HNO1d, self).__init__()

        self.grid_range = grid_range 
        self.full_x_grid = torch.linspace(0, grid_range, grid_size).to(device)
      
        # Ψ 
        _, self.eigenfunctions = get_eigenfunctions(self.full_x_grid, num_eigenfunctions)
        self.eigenfunctions = self.eigenfunctions.detach()  # Make sure it's not part of autograd graph

        self.num_kernel_layers = num_kernel_layers
        self.kernel_layers = nn.ModuleList(
            [
                KernelOperator1D(lifting_dim, num_eigenfunctions, copy.deepcopy(self.eigenfunctions))
                for _ in range(num_kernel_layers)
            ]
        )

        
        self.lift  = nn.Linear(2, lifting_dim) # input channel is 2: (x, a(x))
        self.fc1 = nn.Linear(lifting_dim, 2*lifting_dim)
        self.fc2 = nn.Linear(2*lifting_dim, out_dim)
        
        self.w = nn.ModuleList([nn.Linear(lifting_dim, lifting_dim) for _ in range(self.stu_layers)])


    def forward(self, a):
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
        

        for layer in self.kernel_layers:
            v = layer(v)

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

