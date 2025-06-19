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
class MLP1D(nn.Module):
    def __init__(self, 
                 in_channel, 
                 lifting_dim, 
                 num_eigenfunc, 
                 H,
                 N_H):
        """
        The MLP generating the eigenfunctions. Has several hyperparameters:
        in_channel    - input dimensionality
        num_eigenfunc   - output dimensionality (i.e. number of eigenfunctions)
        H       - hidden layer dimensionality
        N_H     - number of hidden layers
        """
        super(MLP1D, self).__init__()

        # input layer
        self.in_layer = nn.Linear(in_channel,H)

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
        # x = batch_size, grid_size, in_channel
        # input layer + nonlinearity
        ax = x[...,1]
        # ax = batch_size, grid_size -> has grid values
        # print(x)
        x = self.in_layer(x)
        # x = batch_size, grid_size, H
        # hidden layers + nonlinearity
        for layer in self.hidden:
            x = torch.sin(2 * np.pi * layer(x))

        # output layer
        output_linear = self.out_layer(x)
        # output_linear = batch_size, grid_size, lifting_dim * num_eigenfunc
        
        singular_functions = output_linear.view(
            output_linear.shape[0],  # batch_size
            output_linear.shape[1],  # grid_size
            self.lifting_dim,
            self.num_eigenfunc)      # → (b, n, d, l)
        
        singular_functions = singular_functions.permute(0, 2, 3, 1) # → (b, d, l, n)
        
        # We tack on a Gaussian in the a(x) direction to ensure
        # that the integral over the domain converges.
        # i.e; when multiplying the functions phi(ax) by exp(-((ax-mu)/sigma)^2),
        # we ensure that as the grid ax->inf phi(ax) wont be able to go to inf since exp(-((ax-mu)/sigma)^2)->0 
        # and exp move faster than sin(2pi * layer(x))
        # the mu and sigma represent were the functions will be more exprassive (exp(0)=1), 
        # and as they deviate from mu, there value will go to 0.
        ax_tens = torch.einsum('bn,bdln->bdln', ax, torch.ones_like(singular_functions))
        singular_functions = singular_functions * torch.exp( - torch.square((ax_tens-self.mu)/self.sigma))
        # singular_functions = (b=batch_size, d=lifting_dim, l=num_eigenfunc, n=grid_size)
        return singular_functions, torch.abs(self.sigma), self.mu

class MLPGELU1D(nn.Module):
    def __init__(self, 
                 in_channel, 
                 lifting_dim, 
                 num_eigenfunc, 
                 H,
                 N_H):
        """
        The MLP generating the eigenfunctions. Has several hyperparameters:
        in_channel    - input dimensionality
        num_eigenfunc   - output dimensionality (i.e. number of eigenfunctions)
        H       - hidden layer dimensionality
        N_H     - number of hidden layers
        """
        super(MLPGELU1D, self).__init__()

        # input layer
        self.in_layer = nn.Linear(in_channel,H)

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
        # x = batch_size, grid_size, in_channel
        # input layer + nonlinearity
        ax = x[...,1]
        # ax = batch_size, grid_size -> has grid values
        # print(x)
        x = self.in_layer(x)
        # x = batch_size, grid_size, H
        # hidden layers + nonlinearity
        
        for layer in self.hidden:
            x = F.gelu(layer(x))  # or F.relu(layer(x))

        # output layer
        output_linear = self.out_layer(x)
        # output_linear = batch_size, grid_size, lifting_dim * num_eigenfunc
        
        singular_functions = output_linear.view(
            output_linear.shape[0],  # batch_size
            output_linear.shape[1],  # grid_size
            self.lifting_dim,
            self.num_eigenfunc)      # → (b, n, d, l)
        
        singular_functions = singular_functions.permute(0, 2, 3, 1) # → (b, d, l, n)
        
        # We tack on a Gaussian in the a(x) direction to ensure
        # that the integral over the domain converges.
        # i.e; when multiplying the functions phi(ax) by exp(-((ax-mu)/sigma)^2),
        # we ensure that as the grid ax->inf phi(ax) wont be able to go to inf since exp(-((ax-mu)/sigma)^2)->0 
        # and exp move faster than sin(2pi * layer(x))
        # the mu and sigma represent were the functions will be more exprassive (exp(0)=1), 
        # and as they deviate from mu, there value will go to 0.
        ax_tens = torch.einsum('bn,bdln->bdln', ax, torch.ones_like(singular_functions))
        singular_functions = singular_functions * torch.exp( - torch.square((ax_tens-self.mu)/self.sigma))
        # singular_functions = (b=batch_size, d=lifting_dim, l=num_eigenfunc, n=grid_size)
        return singular_functions, torch.abs(self.sigma), self.mu

class LSTM1D(nn.Module):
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
        # x = batch_size, grid_size, in_channel
        # input layer + nonlinearity
        ax = x[...,1]
        # Process input as a sequence (e.g., time or space steps)
        x, _ = self.lstm(x)  # x: (batch, grid_size, H)

        # Project each timestep to output
        output_linear = self.out_layer(x)  # (batch, grid_size, lifting_dim * num_eigenfun
                
        singular_functions = output_linear.view(
            output_linear.shape[0],  # batch_size
            output_linear.shape[1],  # grid_size
            self.lifting_dim,
            self.num_eigenfunc)      # → (b, n, d, l)
        
        # Permute to (B, lifting_dim, num_eigenfunc, N) 
        singular_functions = singular_functions.permute(0, 2, 3, 1)

        # Apply Gaussian weighting along ax, the spatial axis
        ax_tens = torch.einsum('bn,bdln->bdln', ax, torch.ones_like(singular_functions))
        singular_functions = singular_functions * torch.exp(-torch.square((ax_tens - self.mu) / self.sigma))

        return singular_functions, torch.abs(self.sigma), self.mu


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation, padding):
        super().__init__()
        self.conv1 = weight_norm(nn.Conv1d(in_channels, out_channels, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.relu1 = nn.ReLU()
        self.conv2 = weight_norm(nn.Conv1d(out_channels, out_channels, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.relu2 = nn.ReLU()

        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)
    
    def forward(self, x):
        out = self.relu1(self.conv1(x))
        out = self.relu2(self.conv2(out))
        res = x if self.downsample is None else self.downsample(x)

        if out.shape[-1] != res.shape[-1]:
            out = out[..., :res.shape[-1]]  # crop to match

        return out + res


class TCN1D(nn.Module):
    def __init__(self, in_channel, lifting_dim, num_eigenfunc, H, N_H, kernel_size=3):
        super().__init__()
        layers = []
        for i in range(N_H):
            dilation = 2 ** i
            padding = (kernel_size - 1) * dilation
            layers += [TemporalBlock(H if i else in_channel, H, kernel_size, 1, dilation, padding)]

        self.network = nn.Sequential(*layers)
        self.out_layer = nn.Conv1d(H, lifting_dim * num_eigenfunc, kernel_size=1)
        self.lifting_dim = lifting_dim
        self.num_eigenfunc = num_eigenfunc
        self.mu = nn.Parameter(torch.tensor(0.0))
        self.sigma = nn.Parameter(torch.tensor(1.0), requires_grad=True)


    def forward(self, x):
        ax = x[..., 1]  # shape (B, grid)
        x = x.permute(0, 2, 1)  # (B, C, T)
        x = self.network(x)
        x = self.out_layer(x)
        x = x.permute(0, 2, 1)  # (B, T, C)
        x = x.view(x.shape[0], x.shape[1], self.lifting_dim, self.num_eigenfunc)
        x = x.permute(0, 2, 3, 1)  # (B, d, l, T)
        ax_tens = torch.einsum('bn,bdln->bdln', ax, torch.ones_like(x))
        self.sigma.data.clamp_(min=1e-2)
        x = x * torch.exp(-torch.square((ax_tens - self.mu) / self.sigma))
        return x, torch.abs(self.sigma), self.mu


class CONV1D(nn.Module):
    def __init__(self, in_channel, lifting_dim, num_eigenfunc, H, N_H, kernel_size=3):
        """
        TCN version of the MLP generating the eigenfunctions.

        in_channel    - input dimensionality (e.g., 2 for (a(x), x))
        lifting_dim   - latent dim
        num_eigenfunc - number of eigenfunctions
        H             - hidden channel size (conv output channels)
        N_H           - number of TCN layers
        kernel_size   - kernel size for convolutions
        """
        super(CONV1D, self).__init__()

        self.in_layer = nn.Conv1d(in_channel, H, kernel_size=1)  # pointwise conv
        self.hidden = nn.ModuleList()
        for i in range(N_H):
            dilation = 2 ** i
            padding = (kernel_size - 1) * dilation // 2  # 'same' padding
            self.hidden.append(
                nn.Conv1d(H, H, kernel_size=kernel_size, dilation=dilation, padding=padding)
            )

        self.out_layer = nn.Conv1d(H, lifting_dim * num_eigenfunc, kernel_size=1)
        self.lifting_dim = lifting_dim
        self.num_eigenfunc = num_eigenfunc

        self.mu = nn.Parameter(torch.tensor(0.))
        self.mu.requires_grad = True
        self.sigma = nn.Parameter(torch.tensor(1.))

    def forward(self, x):
        # x: (batch, grid, in_channel)
        ax = x[..., 1]  # (batch, grid)

        x = x.permute(0, 2, 1)  # (batch, in_channel, grid)

        x = self.in_layer(x)  # (batch, H, grid)
        for conv in self.hidden:
            x = torch.sin(2 * np.pi * conv(x))  # (batch, H, grid)

        x = self.out_layer(x)  # (batch, lifting_dim * num_eigenfunc, grid)
        x = x.permute(0, 2, 1)  # (batch, grid, lifting_dim * num_eigenfunc)

        # Reshape to (batch, grid, d, l)
        singular_functions = x.view(
            x.shape[0],  # batch
            x.shape[1],  # grid
            self.lifting_dim,
            self.num_eigenfunc
        ).permute(0, 2, 3, 1)  # → (b, d, l, n)

        ax_tens = torch.einsum('bn,bdln->bdln', ax, torch.ones_like(singular_functions))
        singular_functions = singular_functions * torch.exp(-torch.square((ax_tens - self.mu) / self.sigma))

        return singular_functions, torch.abs(self.sigma), self.mu

def compute_gram_matrix_1d(phi, x_grid):
    """
    phi: Tensor of shape (b, d, l, n)
    x_grid: Tensor of shape (n,) — fixed integration grid
    Returns: Gram matrix of shape (b, l, l)
    """
    # Step 1: Compute inner products over (d, n)
    phi_inner = torch.einsum('bdln,bdmn->blmn', phi, phi)  # shape: (b, l, l, n)

    # Step 2: Broadcast fixed x_grid
    # (n,) → (1, 1, 1, n) → repeat to (b, l, l, n)
    integration_domain = x_grid[None, None, None, :].repeat(phi.shape[0], phi_inner.shape[1], phi_inner.shape[2], 1)

    # Step 3: Integrate over n (grid size)
    gram_matrix = torch.trapz(phi_inner, integration_domain, dim=-1)  # shape: (b, l, l)

    return gram_matrix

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
        self.singular_vals = Parameter(torch.randn(num_eigenfunc, num_eigenfunc))
        # self.singular_vals.requires_grad = True
        
    def forward(self, v_t, phi, psi, domain):
        # First calculate inner product of phi * v_t 
        # construct integrand-tensor  
        # v_t = (batch_size = b, lifting_dim = d, grid_size = n)
        # phi = (batch_size = b, num_eigenfunc = l, lifting_dim = d, grid_size = n)
        # integrand = (batch_size = b, num_eigenfunc = l, grid_size = n)
        # multiply for fixed b, n: v_t[b,:,n] with dim d, phi[b,:,:,n] with dim l, 
        # outer product: phi[b,:,n] * v_t[b,:,n] - has dim: bln
        integrand = torch.einsum('bldn,bdn->bln', phi, v_t)        
        
        # construct domain-of-integration tensor
        # torch.ones_like(integrand) - a matrix of ones with integrand dimention
        # domain = (batch_size = b, grid_size = n)
        # The value from domain[b, n] is replicated along the l dimension, 
        # so every element in the slice integration_domain[b, :, n] equals domain[b, n].
        integration_domain = torch.einsum('bn, bln->bln', domain, torch.ones_like(integrand))
        
        # performs integration using the trapezoidal rule along the grid dim, dim 2, n, (start at dim 0).
        # integral = (batch_size = b, num_eigenfunc = l)
        integral = torch.trapz(integrand, integration_domain, dim=2)
        
        # calculate singular_values |self.singular_vals| * integral 
        # self.singular_vals[:,:] * integral[b, :], where b (batch size) stays but the inner dim of the integral l is multiplied from left by sigma
        intermedidiate = torch.einsum('lm, bm->bl', self.singular_vals, integral)
        
        # calculate sat the end by psi 
        # psi = (batch_size = b, lifting_dim = d, num_eigenfunc = l, grid_size = n)
        # mercer_kernel = (batch_size = b, lifting_dim = d, grid_size = n)
        mercer_kernel = torch.einsum('bdln, bl->bdn', psi, intermedidiate)
        
        # Do final non-linearity to find full kernel operation
        output = F.gelu((self.w_lin(v_t.permute(0,2,1))).permute(0,2,1) + mercer_kernel)

        return output

"""The full model"""
class SVD1d(nn.Module):
    def __init__(self, in_channel, num_eigenfunc, H, N_H, lifting_dim, grid_range, grid_size, 
                 kernel_layers=4, out_dim=0, mlp_type=MLP1D, device='cuda'):
        super(SVD1d, self).__init__()

        self.grid_range = grid_range 
        self.full_x_grid = torch.linspace(0, grid_range, grid_size).to(device)
      
        # Φ, Ψ generators
        self.mlp_phi = mlp_type(in_channel, lifting_dim, num_eigenfunc, H, N_H)
        self.mlp_psi = mlp_type(in_channel, lifting_dim, num_eigenfunc, H, N_H)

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
        
        # constructing the eigenfunctions
        psi, sigma_psi, mu_psi  = (self.mlp_psi(z))
        # psi = (batch_size = b, lifting_dim = d, num_eigenfunc = l, grid_size = n)
        
        
        gramm_psi = compute_gram_matrix_1d(psi, self.full_x_grid)
        # gramm_psi = (batch_size = b, num_eigenfunc = l, num_eigenfunc = l)
        

        for _ in range(self.kernel_layers):
            v = self.kernel(v, phi, psi, domain)

        # permute for final projections
        v = v.permute(0,2,1)
        # final projecting function
        v = self.fc1(v)
        v = F.softplus(v)
        output = self.fc2(v)

        return output, gramm_phi, gramm_psi

    def get_grid(self, shape, device):
            # The grid of the solution
            batchsize, size_x = shape[0], shape[1]
            gridx = torch.tensor(np.linspace(0, self.grid_range, size_x), dtype=torch.float)
            gridx = gridx.reshape(1, size_x, 1).repeat([batchsize, 1, 1])
            return gridx.to(device)

