# coding=utf-8
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.utils.data import TensorDataset, DataLoader, Dataset
import numpy as np
import os
import sys
import h5py
from timeit import default_timer

sys.path.append('/u/noamkoren/SVDNO/')
from utils import LpLoss, MaxError
from utils import MatReader, UnitGaussianNormalizer
sys.path.append('/u/noamkoren/SVDNO/baselines/fno/')
from pino_loss import pde_loss



def train_and_test_grid(model, train_loader, test_loader, 
                   ntrain, ntest, epochs, batch_size, in_channels,
                   learning_rate, step_size, gamma, grid_size, out_dim=0, add_grid=True,
                   loss_type='l2', pino=False, scenario="", reduced_resolution=1, reduced_resolution_t=4, device='cuda'):
    

        
    """ Training and testing """
    # optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-6)    
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations)
        
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    myloss = LpLoss(size_average=False)



    train_loss = torch.zeros(epochs)
    test_loss = torch.zeros(epochs)
    test_lm_loss = torch.zeros(epochs)

    for ep in range(epochs):
        model.train()
        t1 = default_timer()
        train_mse = 0
        train_l2 = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            """ x = batch, grid_size, 'in_dim', y = batch, grid_size, 'out_dim' """
            batch_size = y.shape[0]
            optimizer.zero_grad()
            
            if add_grid:
                if in_channels == 2 or in_channels == 1:
                    batchsize, size_x = x.shape[0], x.shape[1]
                    gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
                    grid = gridx.reshape(1, size_x, 1).repeat([batchsize, 1, 1]).to(x.device)
                
                if in_channels >= 3:
                    batchsize, size_x, size_y = x.shape[0], x.shape[1], x.shape[2]
                
                    gridx = torch.linspace(0, 3, size_x, dtype=torch.float32)
                    gridx = gridx.reshape(1, size_x, 1, 1).repeat(batchsize, 1, size_y, 1)

                    gridy = torch.linspace(0, 3, size_y, dtype=torch.float32)
                    gridy = gridy.reshape(1, 1, size_y, 1).repeat(batchsize, size_x, 1, 1)

                    grid = torch.cat((gridx, gridy), dim=-1).to(x.device)

                out = model(x, grid)
            else:
                out = model(x)

            if out_dim:
                if isinstance(grid_size, int):
                    out = out.reshape(batch_size, grid_size, out_dim)
                else:
                    out = out.reshape(batch_size, *grid_size, out_dim)
            else:
                if isinstance(grid_size, int):
                    out = out.reshape(batch_size, grid_size)
                else:
                    out = out.reshape(batch_size, *grid_size)
            if out_dim == 1:
                out = out.squeeze(-1)    
            """ out = batch, grid_size, 'out_dim'   gramm_phi, gramm_psi = batch_size, num_eig, num_eig """
              

            bs = out.shape[0]
            mse = F.mse_loss(out.view(bs, -1), y.view(bs, -1))
            l2 = myloss(out.view(bs, -1), y.view(bs, -1))

            if pino:
                ic_loss, f_loss = pde_loss(out, x, y, scenario, reduced_resolution, reduced_resolution_t, grid)
                l2 = 10.0*l2 + 2.0*ic_loss +1.0*f_loss
                
            if loss_type == 'l2':
                l2.backward()
            elif loss_type == 'mse':
                mse.backward()

            optimizer.step()
            train_mse += mse.item()
            train_l2 += l2.item()
         
         
        scheduler.step() # !!!  
        
        model.eval()
        test_l2 = 0.0
        test_lm = 0.0
        
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                batch_size = y.shape[0]
 
                if add_grid:
                    if in_channels == 2:
                        batchsize, size_x = x.shape[0], x.shape[1]
                        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
                        grid = gridx.reshape(1, size_x, 1).repeat([batchsize, 1, 1]).to(x.device)
                    
                    if in_channels >= 3:
                        batchsize, size_x, size_y = x.shape[0], x.shape[1], x.shape[2]
                    
                        gridx = torch.linspace(0, 3, size_x, dtype=torch.float32)
                        gridx = gridx.reshape(1, size_x, 1, 1).repeat(batchsize, 1, size_y, 1)

                        gridy = torch.linspace(0, 3, size_y, dtype=torch.float32)
                        gridy = gridy.reshape(1, 1, size_y, 1).repeat(batchsize, size_x, 1, 1)

                        grid = torch.cat((gridx, gridy), dim=-1).to(x.device)

                    out = model(x, grid)
                else:
                    out = model(x)

           
                if out_dim:
                    if isinstance(grid_size, int):
                        out = out.reshape(batch_size, grid_size, out_dim)
                    else:
                        out = out.reshape(batch_size, *grid_size, out_dim)
                else:
                    if isinstance(grid_size, int):
                        out = out.reshape(batch_size, grid_size)
                    else:
                        out = out.reshape(batch_size, *grid_size)
                if out_dim == 1:
                    out = out.squeeze(-1)    
                
                bs = out.shape[0]
                tl2 = myloss(out.view(bs, -1), y.view(bs, -1)).item()
                test_l2 += tl2
                
                
                lm = MaxError(out.view(bs, -1), y.view(bs, -1)).item()
                test_lm += lm
                
        train_mse /= len(train_loader)
        train_l2 /= ntrain
        test_lm /= ntest
        
        train_loss[ep] = train_l2
        test_loss[ep] = test_l2
        test_lm_loss[ep] = test_lm

        t2 = default_timer()
        print('Epoch-{}, Time-{:0.4f}, Train-MSE-{:0.4f}, Train-L2-{:0.4f},  Test-L2-{:0.4f},  Test-Lm-{:0.10f}'
            .format(ep, t2-t1, train_mse, train_l2 , test_l2, test_lm))
        last_test_loss = test_l2
        last_test_lm = test_lm

    return last_test_loss, last_test_lm



# def train_and_test(model, train_loader, test_loader,
#                    ntrain, ntest, epochs, batch_size,
#                    learning_rate, step_size, gamma, grid_size, in_dim=1, out_dim=0,
#                    loss_type='l2', pino=False, scenario="", reduced_resolution=1, reduced_resolution_t=4,
#                    device='cuda'):
    

        
#     """ Training and testing """
#     # optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-6)    
#     # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations)
#     # orn_loss_weight = 1
    
#     optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
#     scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

#     myloss = LpLoss(size_average=False)


#     train_loss = torch.zeros(epochs)
#     test_loss = torch.zeros(epochs)

#     for ep in range(epochs):
#         model.train()
#         t1 = default_timer()
#         train_mse = 0
#         train_l2 = 0
#         # train_orn = 0

#         for x, y, grid in train_loader:
#             x, y, grid = x.to(device), y.to(device), grid.to(device)
#             """ x = batch, grid_size, 'in_dim', y = batch, grid_size, 'out_dim' """
#             batch_size = y.shape[0]
#             optimizer.zero_grad()
#             # out, gramm_phi, gramm_psi = model(x)
#             out = model(x, grid)
#             if out_dim:
#                 if isinstance(grid_size, int):
#                     out = out.reshape(batch_size, grid_size, out_dim)
#                 else:
#                     out = out.reshape(batch_size, *grid_size, out_dim)
#             else:
#                 if isinstance(grid_size, int):
#                     out = out.reshape(batch_size, grid_size)
#                 else:
#                     out = out.reshape(batch_size, *grid_size)
#             if out_dim == 1:
#                 out = out.squeeze(-1)    
#             """ out = batch, grid_size, 'out_dim'   gramm_phi, gramm_psi = batch_size, num_eig, num_eig """
             
#             bs = out.shape[0]
#             mse = F.mse_loss(out.view(bs, -1), y.view(bs, -1))
#             l2 = myloss(out.view(bs, -1), y.view(bs, -1))
#             if pino:
#                 ic_loss, f_loss = pde_loss(out, x, y, scenario, reduced_resolution, reduced_resolution_t, grid)
#                 l2 = 10.0*l2 + 2.0*ic_loss +1.0*f_loss
#             # uni = torch.eye(gramm_phi.size()[1]).to(device)
#             # gramm_phi = batch, num_eig, num_eig
#             # orn_phi = torch.mean(((gramm_phi.to(device) - uni).flatten())**2)
#             # orn_psi = torch.mean(((gramm_psi.to(device) - uni).flatten())**2)
#             # orn_s = orn_phi + orn_psi
            
#             if loss_type == 'l2':
#                 # l2_orn = l2 + orn_loss_weight * orn_s
#                 l2_orn = l2
#                 l2_orn.backward()
#             # elif loss_type == 'mse':
#             #     mse_orn = mse + orn_loss_weight * orn_s
#             #     mse_orn.backward()

#             optimizer.step()
#             train_mse += mse.item()
#             train_l2 += l2.item()
#             # train_orn += orn_s.item()
         
         
#         scheduler.step() # !!!  
        
#         model.eval()
#         test_l2 = 0.0
#         # test_orn = 0.0
        
#         with torch.no_grad():
#             for x, y, grid in test_loader:
#                 x, y, grid = x.to(device), y.to(device), grid.to(device)
#                 batch_size = y.shape[0]
#                 # out, gramm_phi, gramm_psi = model(x)
#                 out = model(x, grid)
#                 if out_dim:
#                     if isinstance(grid_size, int):
#                         out = out.reshape(batch_size, grid_size, out_dim)
#                     else:
#                         out = out.reshape(batch_size, *grid_size, out_dim)
#                 else:
#                     if isinstance(grid_size, int):
#                         out = out.reshape(batch_size, grid_size)
#                     else:
#                         out = out.reshape(batch_size, *grid_size)
#                 if out_dim == 1:
#                     out = out.squeeze(-1)    
                
#                 bs = out.shape[0]
#                 tl2 = myloss(out.view(bs, -1), y.view(bs, -1)).item()
#                 test_l2 += tl2
#                 # uni = torch.eye(gramm_phi.size()[1]).to(device)
#                 # orn_phi = torch.mean(((gramm_phi.to(device) - uni).flatten())**2)
#                 # orn_psi = torch.mean(((gramm_psi.to(device) - uni).flatten())**2)
#                 # orn_s = orn_phi + orn_psi
#                 # test_orn += orn_s.item()
    
        
#         train_mse /= len(train_loader)
#         train_l2 /= ntrain
#         # train_orn /= ntrain
#         test_l2 /= ntest
#         # test_orn /= ntest
        
#         train_loss[ep] = train_l2
#         test_loss[ep] = test_l2

#         t2 = default_timer()
#         # print('Epoch-{}, Time-{:0.4f}, Train-MSE-{:0.4f}, Train-orn-{:0.4f}, Train-L2-{:0.4f}, Test-orn-{:0.4f}, Test-L2-{:0.4f}'
#         #     .format(ep, t2-t1, train_mse, train_orn, train_l2, test_orn, test_l2))
#         print('Epoch-{}, Time-{:0.4f}, Train-MSE-{:0.4f}, Train-L2-{:0.4f}, Test-L2-{:0.4f}'
#             .format(ep, t2-t1, train_mse, train_l2, test_l2))
#         last_test_loss = test_l2
#         # last_test_orn = test_orn

#     return last_test_loss

# def read_single_data(
#     file_path, 
#     batch_size=50,
#     initial_step=1,
#     reduced_resolution=1,
#     reduced_resolution_t=1,
#     reduced_batch=1,
#     test_ratio=0.1):
    
#     with h5py.File(file_path, 'r') as f:
#         assert 'tensor' in f.keys(), "'tensor' key missing in file"

#         # Load data
#         _data = np.array(f['tensor'], dtype=np.float32)
#         nt = min(_data.shape[1], f['t-coordinate'].shape[0]) if 't-coordinate' in f else 1

#         # 1D case: [n, t, x]
#         _data = _data[::reduced_batch, ::reduced_resolution_t, ::reduced_resolution]  # downsample
#         _data = np.transpose(_data[:, :, :], (0, 2, 1))  # → [n, x, t]
#         data = _data[:, :, :, None]  # → [n, x, t, 1]

#         # Coordinates
#         x = np.array(f['x-coordinate'], dtype='f')
#         t = np.array(f['t-coordinate'], dtype='f')[:nt] if 't-coordinate' in f else np.array([0], dtype='f')

#         x = torch.tensor(x, dtype=torch.float)
#         t = torch.tensor(t, dtype=torch.float)

#         grid = torch.tensor(x[::reduced_resolution], dtype=torch.float).unsqueeze(-1)

#     data = torch.tensor(data, dtype=torch.float32)  # [n, x, t, 1]
#     total_samples = data.shape[0]
#     split_idx = int(total_samples * (1 - test_ratio))

#     # Inputs: first t steps; Outputs: full sequence
#     x_all = data[:, :, :initial_step, :].squeeze(-1)   # [n, x, initial_step, 1]
#     y_all = data.squeeze()  # [n, x, t]

#     x_train = x_all[:split_idx]
#     y_train = y_all[:split_idx]
#     x_test = x_all[split_idx:]
#     y_test = y_all[split_idx:]
    
    
#     grid_all = grid.unsqueeze(0).repeat(total_samples, 1, 1) # (N, X, 1) 
#     grid_train, grid_test = grid_all[:split_idx], grid_all[split_idx:]


#     print(f"Data loaded: {total_samples} samples, train: {x_train.shape[0]}, test: {x_test.shape[0]}, grid size: {grid.shape[0]}")
#     train_loader = DataLoader(TensorDataset(x_train, y_train, grid_train),
#                               batch_size=batch_size, shuffle=True)
#     test_loader = DataLoader(TensorDataset(x_test, y_test, grid_test),
#                              batch_size=batch_size, shuffle=False, drop_last=True)

#     return x_train, x_test, y_test, train_loader, test_loader

# def read_mult_data_ds(
#     file_path: str,
#     batch_size: int       = 50,
#     initial_step: int     = 1,
#     reduced_resolution: int      = 1,
#     reduced_resolution_t: int    = 1,
#     reduced_batch: int    = 1,
#     test_ratio: float     = 0.1,
# ):
    
#     sub = reduced_resolution
#     sub_t = reduced_resolution_t

#     with h5py.File(file_path, "r") as f:
#         all_seeds   = sorted(f.keys())[::reduced_batch]
#         first_group = f[all_seeds[0]]

#         data_shape  = first_group["data"].shape           # (T, X[,Y], v)
#         dim         = len(data_shape) - 2                 # 1-D or 2-D spatial
#         T_full      = data_shape[0]

#         grid_x = first_group["grid"]["x"][()]
#         grid_t = first_group["grid"]["t"][()]
#         nt     = T_full // reduced_resolution_t

#         if dim == 1:
#             x = torch.tensor(grid_x, dtype=torch.float)
#             t = torch.tensor(grid_t[:T_full], dtype=torch.float)
#             X, T = torch.meshgrid(x, t, indexing="ij")
#             grid = torch.stack((X,T),axis=-1)
#             grid = grid[::sub,::sub_t]
#             x = torch.tensor(grid_x, dtype=torch.float)[::sub]          # (X',)
#             grid = x.unsqueeze(-1)                                      # (X', 1)

#             # שכפול לכל הדגימות ➜ (N, X', 1)
#             grid_all = grid.unsqueeze(0).repeat(len(all_seeds), 1, 1)
#         else:                                            # 2-D
#             grid_y = first_group["grid"]["y"][()]
#             x  = torch.tensor(grid_x, dtype=torch.float)
#             y  = torch.tensor(grid_y, dtype=torch.float)
#             t  = torch.tensor(grid_t[:T_full], dtype=torch.float)
#             X, Y, T = torch.meshgrid(x, y, t, indexing="ij")
#             grid = torch.stack((X,Y,T),axis=-1)
#             grid = grid[::sub,::sub,::sub_t]
            
#             Xv, Yv = torch.meshgrid(x[::sub], y[::sub], indexing="ij")   # (X', Y')
#             grid = torch.stack((Xv, Yv), dim=-1)

#     x_list, y_list = [], []
#     with h5py.File(file_path, "r") as f:
#         for seed in all_seeds:
#             dat = torch.tensor(f[seed]["data"][()], dtype=torch.float)  # (T, X[,Y], v)
#             # → [X[,Y], T, v]
#             perm = list(range(1, len(dat.shape)-1)) + [0, len(dat.shape)-1]
#             dat  = dat.permute(*perm)

#             if dim == 1:
#                 dat = dat[::reduced_resolution, ::reduced_resolution_t]          # [X//r, T//rt, v]
#             else:
#                 dat = dat[
#                     ::reduced_resolution,
#                     ::reduced_resolution,
#                     ::reduced_resolution_t,
#                 ]                                                                 # [X//r, Y//r, T//rt, v]

#             x_list.append(dat[..., :initial_step, :])   # input slice
#             y_list.append(dat)                         # full trajectory

#     x_all = torch.stack(x_list).squeeze(-1)   # [N_seeds, spatial..., initial_step, v]
#     y_all = torch.stack(y_list).squeeze(-1)    # [N_seeds, spatial..., T//rt, v]

#     N        = x_all.shape[0]
#     split    = int(N * (1 - test_ratio))
#     x_train, y_train = x_all[:split], y_all[:split]
#     x_test,  y_test  = x_all[split:], y_all[split:]
    
  
#     # grid_all = grid.unsqueeze(0).repeat(N, 1, 1, 1)
#     grid_train, grid_test = grid_all[:split], grid_all[split:]
#     print(f"Data loaded: {N},x_train: {x_train.shape} grid : {grid.shape}, grid_all: {grid_all.shape}, grid_train: {grid_train.shape}")

#     train_loader = DataLoader(
#         TensorDataset(x_train, y_train, grid_train), batch_size=batch_size, shuffle=True
#     )
#     test_loader = DataLoader(
#         TensorDataset(x_test, y_test, grid_test),  batch_size=batch_size, shuffle=False, drop_last=False
#     )

#     train_loader = DataLoader(
#         TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True
#     )
#     test_loader = DataLoader(
#         TensorDataset(x_test, y_test),  batch_size=batch_size, shuffle=False, drop_last=False
#     )

#     return x_train, x_test, y_test, train_loader, test_loader

# def read_burgers_data(data_path, ntrain, ntest, sub, batch_size, grid_size):
#     dataloader = MatReader(data_path)
#     x_data = dataloader.read_field('a')[:,::sub] # x_data = [2048, grid_size]
#     y_data = dataloader.read_field('u')[:,::sub]

#     x_train = x_data[:ntrain,:]
#     y_train = y_data[:ntrain,:]
#     x_test = x_data[-ntest:,:]
#     y_test = y_data[-ntest:,:]

#     x_train = x_train[:, :, None]
#     x_test = x_test[:, :, None]
    
#     gridx = torch.tensor(np.linspace(0, 1, grid_size), dtype=torch.float)   # (1024,)

#     grid_train = gridx.unsqueeze(-1).repeat(ntrain, 1, 1)   # (N, 1024, 1)
#     grid_test  = gridx.unsqueeze(-1).repeat(ntest,  1, 1)   # (N, 1024, 1)

#     print(grid_train.shape)   # torch.Size([ntrain, 1024, 1])

#     print(f"gridx shape: {gridx.shape}, grid_train shape: {grid_train.shape}, grid_test shape: {grid_test.shape}")

#     train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train, grid_train),
#                                             batch_size=batch_size, shuffle=True)
#     test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test, grid_test),
#                                             batch_size=batch_size, shuffle=False)
#     return x_test, y_test, train_loader, test_loader


# def read_mult_data_sw(
#     file_path: str,
#     batch_size: int       = 50,
#     initial_step: int     = 1,
#     reduced_resolution: int      = 1,
#     reduced_resolution_t: int    = 1,
#     reduced_batch: int    = 1,
#     test_ratio: float     = 0.1,
# ):
    
#     sub = reduced_resolution
#     sub_t = reduced_resolution_t

#     with h5py.File(file_path, "r") as f:
#         all_seeds   = sorted(f.keys())[::reduced_batch]
#         first_group = f[all_seeds[0]]

#         data_shape  = first_group["data"].shape           # (T, X[,Y], v)
#         dim         = len(data_shape) - 2                 # 1-D or 2-D spatial
#         T_full      = data_shape[0]

#         grid_x = first_group["grid"]["x"][()]
#         grid_t = first_group["grid"]["t"][()]
#         nt     = T_full // reduced_resolution_t

#         if dim == 1:
#             x = torch.tensor(grid_x, dtype=torch.float)
#             t = torch.tensor(grid_t[:T_full], dtype=torch.float)
#             X, T = torch.meshgrid(x, t, indexing="ij")
#             grid = torch.stack((X,T),axis=-1)
#             grid = grid[::sub,::sub_t]
#         else:                                            # 2-D
#             grid_y = first_group["grid"]["y"][()]
#             x  = torch.tensor(grid_x, dtype=torch.float)
#             y  = torch.tensor(grid_y, dtype=torch.float)
#             t  = torch.tensor(grid_t[:T_full], dtype=torch.float)
#             X, Y, T = torch.meshgrid(x, y, t, indexing="ij")
#             grid = torch.stack((X,Y,T),axis=-1)
#             grid = grid[::sub,::sub,::sub_t]
            
#             Xv, Yv = torch.meshgrid(x[::sub], y[::sub], indexing="ij")   # (X', Y')
#             grid = torch.stack((Xv, Yv), dim=-1)

#     x_list, y_list = [], []
#     with h5py.File(file_path, "r") as f:
#         for seed in all_seeds:
#             dat = torch.tensor(f[seed]["data"][()], dtype=torch.float)  # (T, X[,Y], v)
#             # → [X[,Y], T, v]
#             perm = list(range(1, len(dat.shape)-1)) + [0, len(dat.shape)-1]
#             dat  = dat.permute(*perm)

#             if dim == 1:
#                 dat = dat[::reduced_resolution, ::reduced_resolution_t]          # [X//r, T//rt, v]
#             else:
#                 dat = dat[
#                     ::reduced_resolution,
#                     ::reduced_resolution,
#                     ::reduced_resolution_t,
#                 ]                                                                 # [X//r, Y//r, T//rt, v]

#             x_list.append(dat[..., :initial_step, :])   # input slice
#             y_list.append(dat)                         # full trajectory

#     x_all = torch.stack(x_list).squeeze(-1)   # [N_seeds, spatial..., initial_step, v]
#     y_all = torch.stack(y_list).squeeze(-1)    # [N_seeds, spatial..., T//rt, v]

#     N        = x_all.shape[0]
#     split    = int(N * (1 - test_ratio))
#     x_train, y_train = x_all[:split], y_all[:split]
#     x_test,  y_test  = x_all[split:], y_all[split:]
    
  
#     grid_all = grid.unsqueeze(0).repeat(N, 1, 1, 1)
#     grid_train, grid_test = grid_all[:split], grid_all[split:]
#     print(f"Data loaded: {N},x_train: {x_train.shape} grid : {grid.shape}, grid_all: {grid_all.shape}, grid_train: {grid_train.shape}")

#     train_loader = DataLoader(
#         TensorDataset(x_train, y_train, grid_train), batch_size=batch_size, shuffle=True
#     )
#     test_loader = DataLoader(
#         TensorDataset(x_test, y_test, grid_test),  batch_size=batch_size, shuffle=False, drop_last=False
#     )

#     return x_train, x_test, y_test, train_loader, test_loader


# def read_darcy2d_data(data_path="/u/noamkoren/SVDNO/data/darcy/2D_DarcyFlow_beta1_0_Train.hdf5", batch_size=16,
#                       initial_step=1, reduced_resolution=1, reduced_resolution_t=1,
#                       reduced_batch=1, test_ratio=0.1):
 
#     with h5py.File(data_path, 'r') as f:
#         u = np.array(f['tensor'], dtype=np.float32)  # shape: [n, t=1, x, y]
#         nu = np.array(f['nu'], dtype=np.float32)     # shape: [n, 1, x, y] or [n, x, y]

#         u = u[::reduced_batch, :, ::reduced_resolution, ::reduced_resolution]
#         u = np.transpose(u, (0, 2, 3, 1))  # → [n, x, y, t]
        
#         if len(nu.shape) == 4:
#             nu = nu[::reduced_batch, :, ::reduced_resolution, ::reduced_resolution]
#             nu = np.transpose(nu, (0, 2, 3, 1))  # → [n, x, y, 1]
#         elif len(nu.shape) == 3:
#             nu = nu[::reduced_batch, ::reduced_resolution, ::reduced_resolution]
#             nu = np.expand_dims(nu, axis=-1)  # → [n, x, y, 1]
#         else:
#             raise ValueError(f"Unexpected shape of 'nu': {nu.shape}")


#     # Trim solution to initial step, and add channel dim
#     data_x = torch.tensor(nu[:, :, :, :initial_step], dtype=torch.float32) # shape: [n, x, y, 1]
#     data_y = torch.tensor(u[:, :, :, :], dtype=torch.float32).squeeze(-1)              # shape: [n, x, y]

#     total_samples = data_x.shape[0]
#     test_split_idx = int(total_samples * (1 - test_ratio))

#     x_train = data_x[:test_split_idx]
#     y_train = data_y[:test_split_idx]
#     x_test = data_x[test_split_idx:]
#     y_test = data_y[test_split_idx:]
    

#     gridx = torch.linspace(0, 3, size_x, dtype=torch.float32, )
#     gridx = gridx.reshape(1, size_x, 1, 1).repeat(batch_size, 1, size_y, 1)

#     gridy = torch.linspace(0, 3, size_y, dtype=torch.float32)
#     gridy = gridy.reshape(1, 1, size_y, 1).repeat(batch_size, size_x, 1, 1)

#     grid = torch.cat((gridx, gridy), dim=-1)

#     grid_all = grid.unsqueeze(0).repeat(total_samples, 1, 1, 1)
#     grid_train, grid_test = grid_all[:test_split_idx], grid_all[test_split_idx:]

#     train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train, grid_train),
#                                                batch_size=batch_size, shuffle=True)
#     test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test, grid_test),
#                                               batch_size=batch_size, shuffle=False, drop_last=True)

#     return x_train, x_test, y_test, train_loader, test_loader

