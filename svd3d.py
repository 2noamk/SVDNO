import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

class MLP3D(nn.Module):
    """
    Feed-forward network that produces `lifting_dim × num_eigenfunc`
    eigen-functions on an (n, m, p) spatial grid.

    Shapes (b ≔ batch, d ≔ lifting_dim, l ≔ #eigenfunc, n,m,p ≔ grid):
        input  : (b, n, m, p, in_channel)
        output : (b, d, l, n, m, p)
    """
    def __init__(self, in_channel, lifting_dim, num_eigenfunc,
                 hidden_dim, n_hidden):
        super().__init__()
        self.in_layer  = nn.Linear(in_channel, hidden_dim)
        self.hidden = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim)
                                     for _ in range(n_hidden)])
        self.out_layer = nn.Linear(hidden_dim, lifting_dim * num_eigenfunc)

        self.lifting_dim   = lifting_dim
        self.num_eigenfunc = num_eigenfunc

        # Gaussian envelope in the x–direction (keeps ∫ |ϕ|² finite)
        self.mu    = nn.Parameter(torch.tensor(0.0))
        self.sigma = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        # x … (batch_size, grid_size_x, grid_size_y, grid_size_z, in_channel)
        ax = x[..., 1]    
        
        x = self.in_layer(x)     
        # x = batch_size, grid_size_x, grid_size_y, grid_size_z, H

        for layer in self.hidden:
            x = torch.sin(2 * np.pi * layer(x))

        output_linear = self.out_layer(x) # (b, n, m, p, d·l)
        singular_functions = output_linear.view(
            *output_linear.shape[:-1],  # (b, n, m, p)
            self.lifting_dim, 
            self.num_eigenfunc
            )       # → (b, n, m, p, d, l)
        singular_functions = singular_functions.permute(0, 4, 5, 1, 2, 3)  # (b, d, l, n, m, p)

        ax_tens = torch.einsum('bnmp,bdlnmp->bdlnmp', ax, torch.ones_like(singular_functions))
        singular_functions = singular_functions * torch.exp( - torch.square((ax_tens-self.mu)/self.sigma))
        # singular_functions = (b=batch_size, d=lifting_dim, l=num_eigenfunc, n=grid_size_x, m=grid_size_y, p=grid_size_z)
        return singular_functions, torch.abs(self.sigma), self.mu
    
def compute_gram_matrix_3d(phi, x_grid, y_grid, z_grid):
    """
    phi      : (b, d, l, n, m, p)
    x_grid   : (n,)   torch tensor
    y_grid   : (m,)   torch tensor
    z_grid   : (p,)   torch tensor
    returns  : (b, l, l)
    """
    inner = torch.einsum('bdlnmp,bdtnmp->bltnmp', phi, phi)  # (b,l,l,n,m,p)
    g_z   = torch.trapz(inner, z_grid, dim=-1)               # (b,l,l,n,m)
    g_y   = torch.trapz(g_z,  y_grid, dim=-1)                # (b,l,l,n)
    gram  = torch.trapz(g_y,  x_grid, dim=-1)                # (b,l,l)
    return gram

class KernelOperator3D(nn.Module):
    def __init__(self, lifting_dim, num_eigenfunc):
        super().__init__()
        self.w_lin = nn.Linear(lifting_dim, lifting_dim)
        self.singular_vals = Parameter(torch.randn(num_eigenfunc,
                                                   num_eigenfunc))

    def forward(self, v_t, phi, psi,
                x_grid, y_grid, z_grid):
        """
        v_t  : (b, d, n, m, p)
        phi  : (b, l, d, n, m, p)
        psi  : (b, d, l, n, m, p)
        """
        integrand   = torch.einsum('bldnmp,bdnmp->blnmp', phi, v_t)
        int_z       = torch.trapz(integrand, z_grid, dim=-1)  # …(b,l,n,m)
        int_y       = torch.trapz(int_z,    y_grid, dim=-1)   # …(b,l,n)
        coeff       = torch.trapz(int_y,    x_grid, dim=-1)   # …(b,l)

        coeff       = torch.einsum('lt,bt->bl', self.singular_vals, coeff)
        kernel      = torch.einsum('bdlnmp,bl->bdnmp', psi, coeff)

        # linear lift + kernel + GELU
        v_projected = self.w_lin(v_t.permute(0, 2, 3, 4, 1)  # (b,n,m,p,d)
                                 ).permute(0, 4, 1, 2, 3)
        return F.gelu(v_projected + kernel)

class SVD3d(nn.Module):
    """
    Lifts a scalar field a(x,y,z) ➜ latent v,
    applies repeated learned kernel operators,
    projects back to a scalar output field.
    """
    def __init__(self, in_channel,
                 num_eigenfunc, H, N_H,
                 lifting_dim,
                 grid_range, grid_size, kernel_layers=4, out_dim=1, num_vars=1, device='cuda'):
        super().__init__()
        self.device = device
        self.grid_range = grid_range  # assume cube domain [0, grid_range]^3
        self.out_dim, self.num_vars = out_dim, num_vars

        self.n, self.m, self.p = (grid_size if isinstance(grid_size, tuple)
                                  else (grid_size,)*3)
        self.full_x_grid = torch.linspace(0, grid_range, self.n).to(device)
        self.full_y_grid = torch.linspace(0, grid_range, self.m).to(device)
        self.full_z_grid = torch.linspace(0, grid_range, self.p).to(device)
        
        # Φ, Ψ generators
        self.mlp_phi = MLP3D(in_channel, lifting_dim,
                             num_eigenfunc, H, N_H)
        self.mlp_psi = MLP3D(in_channel, lifting_dim,
                             num_eigenfunc, H, N_H)

        # self.kernel  = KernelOperator3D(lifting_dim, num_eigenfunc)
        self.layers = nn.ModuleList([
            KernelOperator3D(lifting_dim, num_eigenfunc) for _ in range(kernel_layers)
        ])
        self.kernel_layers = kernel_layers

        self.lift = nn.Linear(in_channel, lifting_dim)
        self.fc1  = nn.Linear(lifting_dim, 2*lifting_dim)
        self.fc2  = nn.Linear(2*lifting_dim, out_dim)

    def get_grid(self, shape, device):
        batchsize, size_x, size_y, size_z = shape[0], shape[1], shape[2], shape[3]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1, 1).repeat([batchsize, 1, size_y, size_z, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1, 1).repeat([batchsize, size_x, 1, size_z, 1])
        gridz = torch.tensor(np.linspace(0, 1, size_z), dtype=torch.float)
        gridz = gridz.reshape(1, 1, 1, size_z, 1).repeat([batchsize, size_x, size_y, 1, 1])
        return torch.cat((gridx, gridy, gridz), dim=-1).to(device)
    
    def forward(self, a):
        """
        a : (b, n, m, p, 1)  -- scalar input field
        """
        if len(a.shape) == 6: # (b,n,m,p,t,v)
            a = a.reshape(-1, a.shape[1], a.shape[2], a.shape[3], a.shape[4])  # (b*v,n,m,p,t)
        grid = self.get_grid(a.shape, a.device) # (b*v, n,m,p,t + 3)
        z    = torch.cat((a, grid), dim=-1)                  # (B,n,m,p,in_ch)
        z = torch.cat((a, grid), dim=-1)  # (b*v, n, m, p, in_channel)

        v = self.lift(z)
        v = v.permute(0, 4, 1, 2, 3) # (b,d,n,m,p)

        phi_t, _, _ = self.mlp_phi(z) # (b,d,l,n,m,p)
        psi, _, _ = self.mlp_psi(z) # (b,d,l,n,m,p)
        gram_phi = compute_gram_matrix_3d(
            phi_t, self.full_x_grid, self.full_y_grid, self.full_z_grid)
        gram_psi = compute_gram_matrix_3d(
            psi, self.full_x_grid, self.full_y_grid, self.full_z_grid)

        # iterate kernel layers
        phi = phi_t.permute(0, 2, 1, 3, 4, 5)   # (b,l,d,n,m,p)
        # for _ in range(self.kernel_layers):
        #     v = self.kernel(v, phi, psi, self.full_x_grid,
        #                     self.full_y_grid, self.full_z_grid)
            
        
        for layer in self.layers:   
            v = layer(v, phi, psi, self.full_x_grid,
                            self.full_y_grid, self.full_z_grid)

        # project back to scalar
        v = v.permute(0, 2, 3, 4, 1) # (b,n,m,p,d)
        v = F.softplus(self.fc1(v))
        out = self.fc2(v)             # (b*v,n,m,p,t)
        if self.num_vars > 1:
            out = out.reshape(-1, *out.shape[1:-1], self.out_dim, self.num_vars)  # (b,n,m,p,t,v)
        return out, gram_phi, gram_psi
    
