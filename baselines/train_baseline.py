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
import pandas as pd
from openpyxl import load_workbook
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import LpLoss, MaxError
from utils import MatReader, UnitGaussianNormalizer
from baselines.fno.pino_loss import pde_loss



def train_and_test_grid(model, train_loader, test_loader, 
                   ntrain, ntest, epochs, batch_size, in_channels,
                   learning_rate, step_size, gamma, grid_size, out_dim=0, num_vars=0, add_grid=True,
                   loss_type='l2', pino=False, scenario="", reduced_resolution=1, reduced_resolution_t=4, device='cuda', physical_dx=None, physical_dt=None):
    

        
    """ Training and testing """
    # optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-6)    
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations)
    
    if loss_type not in ('l2', 'mse'):
        raise ValueError('Supported losses are l2 and mse')
    if pino and (physical_dx is None or physical_dt is None):
        raise ValueError('PINO requires physical_dx and physical_dt from data coordinates, not downsampling factors')
    model = model.to(device)
    
    
    # Count model parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n==== Model Parameter Count ====")
    print(f"Total trainable parameters: {num_params:,}\n")

    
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
                
                elif in_channels in [3, 4]:
                    batchsize, size_x, size_y = x.shape[0], x.shape[1], x.shape[2]
                
                    gridx = torch.linspace(0, 1, size_x, dtype=torch.float32)
                    gridx = gridx.reshape(1, size_x, 1, 1).repeat(batchsize, 1, size_y, 1)

                    gridy = torch.linspace(0, 1, size_y, dtype=torch.float32)
                    gridy = gridy.reshape(1, 1, size_y, 1).repeat(batchsize, size_x, 1, 1)

                    grid = torch.cat((gridx, gridy), dim=-1).to(x.device)
                    
                
                elif in_channels == 6:
                    # x: [B, X, Y, Z, T_in, 6]
                    # B, X, Y, Z, T_in, V = x.shape
                    # device = x.device

                    # gridx = torch.linspace(0, 1, X, device=device).view(1, X, 1, 1, 1).expand(B, X, Y, Z, 1)
                    # gridy = torch.linspace(0, 1, Y, device=device).view(1, 1, Y, 1, 1).expand(B, X, Y, Z, 1)
                    # gridz = torch.linspace(0, 1, Z, device=device).view(1, 1, 1, Z, 1).expand(B, X, Y, Z, 1)
                    # grid  = torch.cat([gridx, gridy, gridz], dim=-1)  # [B, X, Y, Z, 3]



                    batchsize, size_x, size_y, size_z, time, var_size = x.shape
                
                    gridx = torch.linspace(0, 1, size_x, dtype=torch.float32)
                    gridx = gridx.reshape(1, size_x, 1, 1, 1, 1).repeat(batchsize, 1, size_y, size_z, 1, var_size)

                    gridy = torch.linspace(0, 1, size_y, dtype=torch.float32)
                    gridy = gridy.reshape(1, 1, size_y, 1, 1, 1).repeat(batchsize, size_x, 1, size_z, 1, var_size)
                    
                    gridz = torch.linspace(0, 1, size_z, dtype=torch.float32)
                    gridz = gridz.reshape(1, 1, 1, size_z, 1, 1).repeat(batchsize, size_x, size_y, 1, 1, var_size)


                    grid = torch.cat((gridx, gridy, gridz), dim=-2).to(x.device)
                    
                    # print(grid.shape)

                out = model(x, grid)
            else:
                out = model(x)

                    
            if isinstance(out, tuple):
                out = out[0]
            if out_dim and num_vars == 0:
                if isinstance(grid_size, int):
                    out = out.reshape(batch_size, -1, out_dim)
                else:
                    out = out.reshape(batch_size, *grid_size, out_dim)
            elif out_dim and num_vars:
                    if isinstance(grid_size, int):
                        out = out.reshape(batch_size, grid_size, out_dim, num_vars)
                    else:
                        out = out.reshape(batch_size, *grid_size, out_dim, num_vars)
            else:
                if isinstance(grid_size, int):
                    out = out.reshape(batch_size, grid_size)
                else:
                    out = out.reshape(batch_size, *grid_size)
            if out_dim == 1:
                out = out.squeeze(-1)    
            """ out = batch, grid_size, 'out_dim'   gramm_phi, gramm_psi = batch_size, num_eig, num_eig """
              

            bs = out.shape[0]
            mse = F.mse_loss(out.reshape(bs, -1), y.reshape(bs, -1))
            l2 = myloss(out.reshape(bs, -1), y.reshape(bs, -1))

            if pino:
                ic_loss, f_loss = pde_loss(out, x, y, scenario, physical_dx, physical_dt, grid)
                l2 = 10.0*l2 + 2.0*ic_loss +1.0*f_loss
                
            if loss_type == 'l2':
                l2.backward()
            elif loss_type == 'mse':
                mse.backward()

            optimizer.step()
            train_mse += mse.item()
            train_l2 += l2.item()
        
        print(f"Train: x shape: {x.shape}, y shape: {y.shape}, out shape: {out.shape}")

         
        scheduler.step() # !!!  
        
        model.eval()
        test_l2 = 0.0
        test_lm = 0.0
        
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                batch_size = y.shape[0]
 
                if add_grid:
                    if in_channels in (1, 2):
                        batchsize, size_x = x.shape[0], x.shape[1]
                        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
                        grid = gridx.reshape(1, size_x, 1).repeat([batchsize, 1, 1]).to(x.device)
                    
                    if in_channels in [3, 4]:
                        batchsize, size_x, size_y = x.shape[0], x.shape[1], x.shape[2]
                    
                        gridx = torch.linspace(0, 1, size_x, dtype=torch.float32)
                        gridx = gridx.reshape(1, size_x, 1, 1).repeat(batchsize, 1, size_y, 1)

                        gridy = torch.linspace(0, 1, size_y, dtype=torch.float32)
                        gridy = gridy.reshape(1, 1, size_y, 1).repeat(batchsize, size_x, 1, 1)

                        grid = torch.cat((gridx, gridy), dim=-1).to(x.device)
                    if in_channels == 6:
                        batchsize, size_x, size_y, size_z, time, var_size = x.shape
                    
                        gridx = torch.linspace(0, 1, size_x, dtype=torch.float32)
                        gridx = gridx.reshape(1, size_x, 1, 1, 1, 1).repeat(batchsize, 1, size_y, size_z, 1, var_size)

                        gridy = torch.linspace(0, 1, size_y, dtype=torch.float32)
                        gridy = gridy.reshape(1, 1, size_y, 1, 1, 1).repeat(batchsize, size_x, 1, size_z, 1, var_size)
                        
                        gridz = torch.linspace(0, 1, size_z, dtype=torch.float32)
                        gridz = gridz.reshape(1, 1, 1, size_z, 1, 1).repeat(batchsize, size_x, size_y, 1, 1, var_size)


                        grid = torch.cat((gridx, gridy, gridz), dim=-2).to(x.device)


                    out = model(x, grid)
                else:
                    out = model(x)
                    
                if isinstance(out, tuple):
                    out = out[0]
                if out_dim and num_vars == 0:
                    if isinstance(grid_size, int):
                        out = out.reshape(batch_size, grid_size, out_dim)
                    else:
                        out = out.reshape(batch_size, *grid_size, out_dim)
                elif out_dim and num_vars:
                    if isinstance(grid_size, int):
                        out = out.reshape(batch_size, grid_size, out_dim, num_vars)
                    else:
                        out = out.reshape(batch_size, *grid_size, out_dim, num_vars)
                
                else:
                    if isinstance(grid_size, int):
                        out = out.reshape(batch_size, grid_size)
                    else:
                        out = out.reshape(batch_size, *grid_size)
                if out_dim == 1:
                    out = out.squeeze(-1)    
                
                bs = out.shape[0]
                tl2 = myloss(out.reshape(bs, -1), y.reshape(bs, -1)).item()
                test_l2 += tl2
                
                
                lm = MaxError(out.reshape(bs, -1), y.reshape(bs, -1)).item()
                test_lm += lm
        
        print(f"Test: x shape: {x.shape}, y shape: {y.shape}, out shape: {out.shape}")

        
        train_mse /= len(train_loader)
        train_l2 /= ntrain
        test_l2 /= ntest
        test_lm /= ntest
        
        train_loss[ep] = train_l2
        test_loss[ep] = test_l2
        test_lm_loss[ep] = test_lm

        t2 = default_timer()
        print('Epoch-{}, Time-{:0.4f}, Train-MSE-{:0.4f}, Train-L2-{:0.4f},  Test-L2-{:0.10f},  Test-Lm-{:0.10f}'
            .format(ep, t2-t1, train_mse, train_l2 , test_l2, test_lm))
        last_test_loss = test_l2
        last_test_lm = test_lm

    return last_test_loss, last_test_lm


def add_spectral_to_excel(data_name, model_name, num_eigenfunctions, lifting_dim, last_test_loss,
                          last_test_lm, learning_rate, kernel_layers, gamma, step_size):
    file_path = f'/u/noamkoren/SVDNO/baselines/spectral/{data_name}_{model_name}.xlsx'
    if not os.path.exists(file_path):
        df = pd.DataFrame(columns=['num_eigenfunctions', 'lifting_dim', 'test_loss', 'test_lm', 'learning_rate'])
        df.to_excel(file_path, index=False)

    df = pd.read_excel(file_path)
    new_row = {
        'num_eigenfunctions': num_eigenfunctions,
        'lifting_dim': lifting_dim,
        'test_loss': last_test_loss,
        'test_lm': last_test_lm,
        'learning_rate': learning_rate,
        'kernel_layers': kernel_layers,
        'step_size': step_size,
        'gamma': gamma
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    df.to_excel(file_path, index=False)
                   
