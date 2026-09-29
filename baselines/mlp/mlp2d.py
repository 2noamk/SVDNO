import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.nn.parameter import Parameter
from timeit import default_timer

import sys
sys.path.append('/u/noamkoren/SVDNO/')

"""The kernel operator class, maps v_{t} to v_{t+1}."""
class KernelOperator2D11(nn.Module):
    def __init__(self, lifting_dim, n, m):
        """
        The kernel operator. Maps v_{t} to v_{t+1}.
        Has hyperparameters
        lifting_dim  - the latent dimensionality
        num_eigenfunc   - the number of eigenfunctions
        """
        super(KernelOperator2D, self).__init__()

        # linear transform
        self.w_lin = nn.Linear(lifting_dim, lifting_dim)

        # kernel parameterisation
        self.kernel = Parameter(torch.randn(lifting_dim, lifting_dim, n, m, n, m))  # (d, l, d, n, m, x, y)
        # self.mp.requires_grad = True

    def forward(self, v_t, x_grid, y_grid):
        """
        batch_size = b, num_eigenfunc = l, lifting_dim = d, grid_size_x = n, grid_size_y = m
        v_t: (b, d, n, m)
        phi: (b, l, d, n, m)
        psi: (b, d, l, n, m)
        x_grid: (n,)
        y_grid: (m,)
        """

        # Step 1: Compute the integrand: inner product over d
        # Result: (b, l, n, m)
        integrand = torch.einsum('bldnmxy,bdnm->blnmxy', self.kernel, v_t)

        # Step 2: Integrate over y (dim=-1), then x (dim=-1 after y is reduced)
        # Result: (b, l)
        integral_y = torch.trapz(integrand, y_grid, dim=-1)      # shape: (b, l, n, m, x)
        v_new = torch.trapz(integral_y, x_grid, dim=-1)       # shape: (b, l, n, m)

        output = F.gelu(self.w_lin(v_t.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) + v_new)

        return output


class KernelOperator2D22(nn.Module):
    """
    Direct–MLP-Kernel operator: learns  κ((x,y),(X,Y)) with one small MLP.
    """
    def __init__(self, lifting_dim, n, m, hidden=64):
        super().__init__()
        self.d, self.n, self.m = lifting_dim, n, m
        # Φ : R⁴ → R^{d_out*d_in}
        self.mlp = nn.Sequential(
            nn.Linear(4, hidden), nn.GELU(),
            nn.Linear(hidden, lifting_dim * lifting_dim)
        )
        self.w_lin = nn.Linear(lifting_dim, lifting_dim)
        
        self.kernel = Parameter(torch.randn(lifting_dim, lifting_dim, n, m, n, m))


    def forward(self, v_t, x_grid, y_grid):
        """
        v : (b, d_in, n, m)
        returns (b, d_out, n, m)
        """

        # integrand: sum over input-channels i
        integrand = torch.einsum('ldxyXY, bdXY -> ldxyXY', self.kernel, v_t)
        # integrate over X-grid then Y-grid
        v_new = torch.trapz(
                    torch.trapz(integrand, y_grid, dim=-1), x_grid, dim=-1
                )                                 # (b,d,n,m)

        out = F.gelu(self.w_lin(v_t.transpose(1,3).transpose(1,2))  # (b,d,n,m)
                     + v_new)
        return out

class KernelOperator2D(nn.Module):
    def __init__(self, d, n, m, hidden=64):
        super().__init__()
        self.d, self.n, self.m = d, n, m
        self.w_lin = nn.Linear(d, d)

        # MLP:  (x,y,X,Y) ↦ R^{d²}
        self.mlp = nn.Sequential(
            nn.Linear(4, hidden), nn.GELU(),
            nn.Linear(hidden, d * d)
        )

        # pre-compute all coordinate pairs once
        x = torch.linspace(0, 1, n)
        y = torch.linspace(0, 1, m)
        X, Y, Xp, Yp = torch.meshgrid(x, y, x, y, indexing='ij')
        coords = torch.stack([X, Y, Xp, Yp], dim=-1)        # (n,m,n,m,4)
        self.register_buffer('coords', coords.view(-1, 4))  # (n²m²,4)

    def forward(self, v):
        """
        v: (b, d, n, m)
        returns (b, d, n, m)
        """
        b, d, n, m = v.shape
        # build kernel on the fly → (d_out,d_in,n,m,n,m)
        K = ( self.mlp(self.coords)                # (N, d²)
                .view(n, m, n, m, d, d)
                .permute(4, 5, 0, 1, 2, 3) )       # (o,d,x,y,X,Y)

        v_new = torch.einsum('odxyXY, b d X Y -> b o x y', K, v)

        lin = self.w_lin(v.transpose(1,3).transpose(1,2))   # (b,o,x,y)
        lin = lin.transpose(1,2).transpose(2,3)

        return F.gelu(lin + v_new)

"""The full model"""
class MLP2d(nn.Module):
    def __init__(self, in_channel, lifting_dim, grid_range, grid_size, 
                 kernel_layers=4, out_dim=1, mlp_type=None, device='cuda'):
        super(MLP2d, self).__init__()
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



        self.kernel = KernelOperator2D(lifting_dim, self.n, self.m)
        self.kernel_layers = kernel_layers
        
        self.lift = nn.Linear(in_channel, lifting_dim)
        self.fc1 = nn.Linear(lifting_dim, 2 * lifting_dim)
        self.fc2 = nn.Linear(2 * lifting_dim, out_dim)

    def forward(self, a, grid=None):
        # a: (b, n, m, 1)
        grid = self.get_grid(a.shape, a.device)  # (b, n, m, 2)
        z = torch.cat((a, grid), dim=-1)         # (b, n, m, in_channel)

        # Lift to latent space
        v = self.lift(z).permute(0, 3, 1, 2)     # (b, d, n, m)

        # Repeated kernel operator layers
        for _ in range(self.kernel_layers):
            v = self.kernel(v)

        # Final projection
        v = v.permute(0, 2, 3, 1)  # (b, n, m, d)
        v = F.softplus(self.fc1(v))
        output = self.fc2(v)      # (b, n, m, 1)

        return output

    def get_grid(self, shape, device): 
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        
        gridx = torch.linspace(0, 3, size_x, dtype=torch.float32, device=device)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat(batchsize, 1, size_y, 1)

        gridy = torch.linspace(0, 3, size_y, dtype=torch.float32, device=device)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat(batchsize, size_x, 1, 1)

        grid = torch.cat((gridx, gridy), dim=-1)
        return grid
