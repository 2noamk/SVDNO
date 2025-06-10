import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


from svd3d import MLP3D, compute_gram_matrix_3d, KernelOperator3D

class SVD3d(nn.Module):
    """
    Lifts a scalar field a(x,y,z) ➜ latent v,
    applies repeated learned kernel operators,
    projects back to a scalar output field.
    """
    def __init__(self, in_channel,
                 num_eigenfunc, H, N_H,
                 lifting_dim,
                 grid_range, grid_size, kernel_layers=4, out_dim=1, device='cuda'):
        super().__init__()
        self.device = device
        self.grid_range = grid_range  # assume cube domain [0, grid_range]^3


        self.n, self.m, self.p = (grid_size if isinstance(grid_size, tuple)
                                  else (grid_size,)*3)
        self.full_x_grid = torch.linspace(0, grid_range, self.n).to(device)
        self.full_y_grid = torch.linspace(0, grid_range, self.m).to(device)
        self.full_z_grid = torch.linspace(0, grid_range, self.p).to(device)

        # Φ generator
        self.mlp_phi = MLP3D(in_channel, lifting_dim,
                             num_eigenfunc, H, N_H)

        self.kernel  = KernelOperator3D(lifting_dim, num_eigenfunc)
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
        grid = self.get_grid(a.shape, a.device) # (b,n,m,p,3)
        z    = torch.cat((a, grid), dim=-1)                  # (B,n,m,p,in_ch)
        z = torch.cat((a, grid), dim=-1)  # (b, n, m, p, in_channel)

        v = self.lift(z).permute(0, 4, 1, 2, 3) # (b,d,n,m,p)

        phi_t, _, _ = self.mlp_phi(z) # (b,d,l,n,m,p)
        gram_phi = compute_gram_matrix_3d(
            phi_t, self.full_x_grid, self.full_y_grid, self.full_z_grid)

        # iterate kernel layers
        phi = phi_t.permute(0, 2, 1, 3, 4, 5)   # (b,l,d,n,m,p)
        for _ in range(self.kernel_layers):
            v = self.kernel(v, phi, phi_t, self.full_x_grid,
                            self.full_y_grid, self.full_z_grid)

        # project back to scalar
        v = v.permute(0, 2, 3, 4, 1) # (b,n,m,p,d)
        v = F.softplus(self.fc1(v))
        out = self.fc2(v)             # (b,n,m,p,1)
        return out, gram_phi, gram_phi
    
