import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.nn.parameter import Parameter
from timeit import default_timer

import sys
sys.path.append('/u/noamkoren/SiNO/')
"""The MLP class, returns the eigenfunctions"""
class MLP2D(nn.Module):
    def __init__(self, in_channel, lifting_dim, num_eigenfunc, H, N_H):
        """
        The MLP generating the eigenfunctions. Has several hyperparameters:
        in_channel    - input dimensionality
        num_eigenfunc   - output dimensionality (i.e. number of eigenfunctions)
        H       - hidden layer dimensionality
        N_H     - number of hidden layers
        """
        super(MLP2D, self).__init__()

        # input layer
        self.in_layer = nn.Linear(in_channel, H)

        # hidden layer
        self.hidden = nn.ModuleList()
        for k in range(N_H):
            self.hidden.append(nn.Linear(H, H))

        # Output layer
        self.out_layer = nn.Linear(H, lifting_dim * num_eigenfunc)
        self.lifting_dim = lifting_dim
        self.num_eigenfunc = num_eigenfunc

        # the gaussian parameters:
        # offset (average)
        self.mu = torch.nn.Parameter(torch.tensor(0.))
        # Standard deviation
        self.sigma = torch.nn.Parameter(torch.tensor(1.))

    def forward(self, x):
        "Feedforward, nonlinearity is sinusoid"
        # x = batch_size, grid_size_x, grid_size_y, in_channel
        # input layer + nonlinearity
        ax = x[...,1]
        # ax = batch_size, grid_size_x, grid_size_y -> has grid values
        # print(x)
        x = self.in_layer(x)
        # x = batch_size, grid_size_x, grid_size_y, H
        # hidden layers + nonlinearity
        for layer in self.hidden:
            x = torch.sin(2 * np.pi * layer(x))
        # output layer
        output_linear = self.out_layer(x)
        # output_linear = batch_size, grid_size_x, grid_size_y, lifting_dim * num_eigenfunc

        singular_functions = output_linear.view(
            output_linear.shape[0],  # batch_size
            output_linear.shape[1],  # grid_size_x
            output_linear.shape[2],  # grid_size_y
            self.lifting_dim,
            self.num_eigenfunc)      # → (b, n, m, d, l)
        
        singular_functions = singular_functions.permute(0, 3, 4, 1, 2) # → (b, d, l, n, m)
        

        # We tack on a Gaussian in the a(x) direction to ensure
        # that the integral over the domain converges
        ax_tens = torch.einsum('bnm,bdlnm->bdlnm', ax, torch.ones_like(singular_functions))
        singular_functions = singular_functions * torch.exp( - torch.square((ax_tens-self.mu)/self.sigma))
        # singular_functions = (b=batch_size, d=lifting_dim, l=num_eigenfunc, n=grid_size_x, m=grid_size_y)
        return singular_functions, torch.abs(self.sigma), self.mu

class CONV2D(nn.Module):
    def __init__(self, in_channel, lifting_dim, num_eigenfunc, H, N_H, kernel_size=3):
        super().__init__()

        self.in_layer = nn.Conv2d(in_channel, H, kernel_size=1)  # pointwise conv

        self.hidden = nn.ModuleList()
        for i in range(N_H):
            dilation = 2 ** i
            padding = ((kernel_size - 1) * dilation) // 2
            self.hidden.append(
                nn.Conv2d(H, H, kernel_size=kernel_size, dilation=dilation, padding=padding)
            )

        self.out_layer = nn.Conv2d(H, lifting_dim * num_eigenfunc, kernel_size=1)

        self.lifting_dim = lifting_dim
        self.num_eigenfunc = num_eigenfunc

        self.mu = nn.Parameter(torch.tensor(0.0))
        self.sigma = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        # x: (batch, grid_x, grid_y, in_channel)
        B, Nx, Ny, C = x.shape
        ax = x[..., 1]  # shape (B, Nx, Ny)

        x = x.permute(0, 3, 1, 2)  # → (B, in_channel, Nx, Ny)

        x = self.in_layer(x)
        for conv in self.hidden:
            x = torch.sin(2 * np.pi * conv(x))

        x = self.out_layer(x)  # → (B, lifting_dim * num_eigenfunc, Nx, Ny)

        # reshape to (B, lifting_dim, num_eigenfunc, Nx, Ny)
        x = x.view(B, self.lifting_dim, self.num_eigenfunc, Nx, Ny)

        # Gaussian modulation
        ax_tens = torch.einsum('bnm,bdlnm->bdlnm', ax, torch.ones_like(x))
        x = x * torch.exp(-torch.square((ax_tens - self.mu) / self.sigma))

        return x, torch.abs(self.sigma), self.mu

class LSTM2D(nn.Module):
    """
    Generates eigenfunctions with an LSTM backbone instead of an MLP.

    Parameters
    ----------
    in_channel : int
        Dimensionality of each time-step (was `in_channel` in the MLP).
    hidden_size : int
        Number of hidden units in each LSTM layer (was `H`).
    num_layers : int
        How many stacked LSTM layers to use (was `N_H`).
    lifting_dim : int
        Output width per eigenfunction (kept from the original code).
    num_eigenfunc : int
        Number of eigenfunctions to generate (kept from the original code).
    """
    def __init__(self,
                 in_channel, 
                 lifting_dim, 
                 num_eigenfunc, 
                 H,
                 N_H):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=in_channel,
            hidden_size=H,
            num_layers=N_H,
            batch_first=True  # shape = (B, T, F)
        )

        self.out_layer = nn.Linear(
            H,
            lifting_dim * num_eigenfunc
        )

        self.lifting_dim = lifting_dim
        self.num_eigenfunc = num_eigenfunc

        self.mu    = nn.Parameter(torch.tensor(0.0))
        self.sigma = nn.Parameter(torch.tensor(1.0))
    def forward(self, x):
        # x shape: (batch, grid_x, grid_y, in_channel)
        B, Nx, Ny, C = x.shape
        ax = x[..., 1]  # shape: (B, Nx, Ny)

        # Flatten spatial grid as a sequence: (B, Nx*Ny, C)
        x_seq = x.view(B, Nx * Ny, C)

        # Apply LSTM to sequence
        lstm_out, _ = self.lstm(x_seq)  # shape: (B, Nx*Ny, H)

        # Project each timestep
        out = self.out_layer(lstm_out)  # (B, Nx*Ny, lifting_dim * num_eigenfunc)

        # Reshape: (B, Nx, Ny, lifting_dim, num_eigenfunc)
        out = out.view(B, Nx, Ny, self.lifting_dim, self.num_eigenfunc)

        # Permute to (B, d, l, Nx, Ny)
        out = out.permute(0, 3, 4, 1, 2)

        # Apply Gaussian modulation
        ax_tens = torch.einsum('bnm,bdlnm->bdlnm', ax, torch.ones_like(out))
        out = out * torch.exp(-torch.square((ax_tens - self.mu) / self.sigma))

        return out, torch.abs(self.sigma), self.mu

class TemporalBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation, padding):
        super().__init__()
        self.conv1 = weight_norm(nn.Conv2d(in_channels, out_channels, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.relu1 = nn.ReLU()
        self.conv2 = weight_norm(nn.Conv2d(out_channels, out_channels, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.relu2 = nn.ReLU()

        self.downsample = nn.Conv2d(in_channels, out_channels, kernel_size=1) \
            if in_channels != out_channels else None

        self.init_weights()

    def init_weights(self):
        nn.init.normal_(self.conv1.weight, 0, 0.01)
        nn.init.normal_(self.conv2.weight, 0, 0.01)
        if self.downsample is not None:
            nn.init.normal_(self.downsample.weight, 0, 0.01)

    def forward(self, x):
        out = self.relu1(self.conv1(x))
        out = self.relu2(self.conv2(out))
        res = x if self.downsample is None else self.downsample(x)

        # Crop output to match residual if needed
        if out.shape[-2:] != res.shape[-2:]:
            out = out[..., :res.shape[-2], :res.shape[-1]]

        return out + res

class TCN2D(nn.Module):
    def __init__(self, in_channel, lifting_dim, num_eigenfunc, H, N_H, kernel_size=3):
        super().__init__()

        layers = []
        for i in range(N_H):
            dilation = 2 ** i
            padding = ((kernel_size - 1) * dilation) // 2
            layers.append(TemporalBlock2D(
                H if i else in_channel,
                H,
                kernel_size=kernel_size,
                stride=1,
                dilation=dilation,
                padding=padding
            ))

        self.network = nn.Sequential(*layers)
        self.out_layer = nn.Conv2d(H, lifting_dim * num_eigenfunc, kernel_size=1)

        self.lifting_dim = lifting_dim
        self.num_eigenfunc = num_eigenfunc
        self.mu = nn.Parameter(torch.tensor(0.0))
        self.sigma = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        # x: (B, Nx, Ny, C)
        B, Nx, Ny, C = x.shape
        ax = x[..., 1]  # shape (B, Nx, Ny)

        # Convert to channel-first format for Conv2d
        x = x.permute(0, 3, 1, 2)  # (B, C, Nx, Ny)

        x = self.network(x)
        x = self.out_layer(x)  # (B, d*l, Nx, Ny)

        # Reshape to (B, d, l, Nx, Ny)
        x = x.view(B, self.lifting_dim, self.num_eigenfunc, Nx, Ny)

        # Gaussian modulation
        ax_tens = torch.einsum('bnm,bdlnm->bdlnm', ax, torch.ones_like(x))
        x = x * torch.exp(-torch.square((ax_tens - self.mu) / self.sigma))

        return x, torch.abs(self.sigma), self.mu

def compute_gram_matrix_2d(phi, x_grid, y_grid):
    """
    phi: Tensor of shape (b, d, l, n, m)
    x_grid: Tensor of shape (n,) — x-axis grid
    y_grid: Tensor of shape (m,) — y-axis grid
    Returns: Gram matrix of shape (b, l, l)
    """
    # Step 1: Compute inner product over channels and spatial dimensions: (d, n, m)
    phi_inner = torch.einsum('bdlnm,bdtnm->bltnm', phi, phi)  # shape: (b, l, l, n, m)

    # Step 2: Integrate over x and y using trapz
    # First integrate over y (axis=-1), then x (axis=-2)
    phi_integrated_y = torch.trapz(phi_inner, y_grid, dim=-1)    # shape: (b, l, l, n)
    gram_matrix = torch.trapz(phi_integrated_y, x_grid, dim=-1)  # shape: (b, l, l)

    return gram_matrix

"""The kernel operator class, maps v_{t} to v_{t+1}."""
class KernelOperator2D(nn.Module):
    def __init__(self, lifting_dim, num_eigenfunc):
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
        self.singular_vals = Parameter(torch.randn(num_eigenfunc, num_eigenfunc))
        # self.mp.requires_grad = True

    def forward(self, v_t, phi, psi, x_grid, y_grid):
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
        integrand = torch.einsum('bldnm,bdnm->blnm', phi, v_t)

        # Step 2: Integrate over y (dim=-1), then x (dim=-1 after y is reduced)
        # Result: (b, l)
        integral_y = torch.trapz(integrand, y_grid, dim=-1)      # shape: (b, l, n)
        integral = torch.trapz(integral_y, x_grid, dim=-1)       # shape: (b, l)

        # Step 3: Multiply with singular values: (l, t) @ (b, l)ᵗ → (b, m)
        # Result: (b, l)
        intermedidiate = torch.einsum('lt,bt->bl', self.singular_vals, integral)

        # Step 4: Project back using ψ: (b, d, l, n, m) × (b, l) → (b, d, n, m)
        mercer_kernel = torch.einsum('bdlnm,bl->bdnm', psi, intermedidiate)

        # Step 5: Add linear transformation of v_t and apply GELU nonlinearity
        output = F.gelu(self.w_lin(v_t.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) + mercer_kernel)

        return output

"""The full model"""
class SVD2d(nn.Module):
    def __init__(self, in_channel, num_eigenfunc, H, N_H, lifting_dim, grid_range, grid_size, 
                 kernel_layers=4, out_dim=0, mlp_type=MLP2D, device='cuda'):
        super(SVD2d, self).__init__()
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


        # Φ, Ψ generators
        self.mlp_phi = mlp_type(in_channel, lifting_dim, num_eigenfunc, H, N_H)
        self.mlp_psi = mlp_type(in_channel, lifting_dim, num_eigenfunc, H, N_H)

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

        # Construct right eigenfunctions (psi)
        psi, sigma_psi, mu_psi = self.mlp_psi(z)     # (b, d, l, n, m)
        gramm_psi = compute_gram_matrix_2d(psi, self.full_x_grid, self.full_y_grid)

        # Repeated kernel operator layers
        for _ in range(self.kernel_layers):
            v = self.kernel(v, phi, psi, self.full_x_grid, self.full_y_grid)

        # Final projection
        v = v.permute(0, 2, 3, 1)  # (b, n, m, d)
        v = F.softplus(self.fc1(v))
        output = self.fc2(v)      # (b, n, m, 1)

        return output, gramm_phi, gramm_psi

    def get_grid(self, shape, device): 
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        
        gridx = torch.linspace(0, 3, size_x, dtype=torch.float32, device=device)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat(batchsize, 1, size_y, 1)

        gridy = torch.linspace(0, 3, size_y, dtype=torch.float32, device=device)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat(batchsize, size_x, 1, 1)

        grid = torch.cat((gridx, gridy), dim=-1)
        return grid
