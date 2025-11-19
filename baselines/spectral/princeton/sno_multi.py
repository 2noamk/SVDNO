import numpy as np
import torch
import copy
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from torch.nn.parameter import Parameter
from timeit import default_timer


import sys
sys.path.append('/u/noamkoren/SVDNO/')

import torch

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

def circular_convolve_fft_vector(v_batch: torch.Tensor, psi_bank: torch.Tensor):
    """
    Perform circular convolution via FFT for a batch of vector-valued signals with multiple eigenfunctions.

    Args:
        v_batch: (B, d, N) input signals
        psi_bank: (K, N) eigenfunctions

    Returns:
        convolved: (B, d, K, N), each entry is psi_k * v_b,d (circular conv)
    """
    B, d, N = v_batch.shape
    K = psi_bank.shape[0]

    # FFT: (B, d, N)
    v_f = torch.fft.fft(v_batch)         # (B, d, N)
    psi_f = torch.fft.fft(psi_bank)      # (K, N)

    # Reshape for broadcasting:
    v_f = v_f.unsqueeze(2)               # (B, d, 1, N)
    psi_f = psi_f.unsqueeze(0).unsqueeze(0)  # (1, 1, K, N)

    # Element-wise multiplication in Fourier domain
    product = v_f * psi_f                # (B, d, K, N)

    convolved = torch.fft.ifft(product).real  # (B, d, K, N)
    return convolved

class KernelOperator1D(nn.Module):
    def __init__(self, lifting_dim, num_eigenfunc, eigenfunctions, num_dims):
        """
        The kernel operator. Maps v_{t} to v_{t+1}.
        Has hyperparameters
        lifting_dim  - the latent dimensionality
        num_eigenfunc   - the number of eigenfunctions
        num_dims         - number of dimensions (d)
        """
        super(KernelOperator1D, self).__init__()

        self.num_dims = num_dims  # Number of dimensions (d)
        self.eigenfunctions = eigenfunctions.T  # shape: (k, n)
        
        # Each dimension has num_eigenfunc learnable parameters (theta)
        self.theta = Parameter(torch.randn(num_dims, num_eigenfunc))  # shape: (d, k)
        
        # linear transform for each dimension
        self.w_lin = nn.Linear(lifting_dim, lifting_dim)
        
    def forward(self, v_t):
        """
        Forward pass: applies the spectral filter and kernel operation.
        
        v_t: tensor of shape (B, d, N) (batch_size, num_dims, grid_size)
        """
        
        # Convolution: (b, d, k, n)
        res = circular_convolve_fft_vector(v_t, self.eigenfunctions)

        # Apply spectral filter per dimension
        # (b, d, n) = sum over k of θ_k * res[..., k, :]
        spectral_kernel = torch.sum(self.theta.view(1, self.num_dims, -1, 1) * res, dim=2)  # shape: (b, d, n)
        
        # Do final non-linearity to find full kernel operation
        output = F.gelu((self.w_lin(v_t.permute(0, 2, 1))).permute(0, 2, 1) + spectral_kernel)

        return output


"""The full model"""
class SNO_Multi_1d(nn.Module):
    def __init__(self, num_eigenfunctions=4, lifting_dim=64, grid_range=1, grid_size=1, 
                 num_kernel_layers=4, out_dim=1, device='cuda'):
        super(SNO_Multi_1d, self).__init__()

        self.grid_range = grid_range 
        self.full_x_grid = torch.linspace(0, grid_range, grid_size).to(device)
      
        # Ψ 
        _, self.eigenfunctions = get_eigenfunctions(self.full_x_grid, num_eigenfunctions)
        self.eigenfunctions = self.eigenfunctions.detach()  # Make sure it's not part of autograd graph

        self.num_kernel_layers = num_kernel_layers
        self.kernel_layers = nn.ModuleList(
            [
                KernelOperator1D(lifting_dim=lifting_dim, num_eigenfunc=num_eigenfunctions, eigenfunctions=copy.deepcopy(self.eigenfunctions), num_dims=lifting_dim)
                for _ in range(num_kernel_layers)
            ]
        )

        
        self.lift  = nn.Linear(2, lifting_dim) # input channel is 2: (x, a(x))
        self.fc1 = nn.Linear(lifting_dim, 2*lifting_dim)
        self.fc2 = nn.Linear(2*lifting_dim, out_dim)

    def forward(self, a):
        # a = (batch_size, grid_size, 1)
        grid = self.get_grid(a.shape, a.device)
        # grid = (batch_size, grid_size, 1)
        z = torch.cat((a, grid), dim=-1)
        # z = (batch_size, grid_size, 2) (2: (a(x), x))
        
        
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
