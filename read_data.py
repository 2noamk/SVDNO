import numpy as np
import math as mt
import torch
import sys
import h5py
import os
from torch.utils.data import TensorDataset, DataLoader
sys.path.append(f'/u/noamkoren/SVDNO/')
from utils import MatReader, UnitGaussianNormalizer


def read_AC_data(data_path, ntrain, ntest, r, s, batch_size):
    reader = MatReader(data_path)
    x_train = reader.read_field('coeff')[:ntrain,::r,::r][:,:s,:s]
    """
        reader.read_field('coeff') = 1500, 129, 129
        reader.read_field('coeff')[:ntrain,::r,::r] = ntrain=1400, 43, 43
        reader.read_field('coeff')[:ntrain,::r,::r][:,:s,:s] = 1400, 43, 43
        x_train = 1400, 43, 43
    """
    y_train = reader.read_field('sol')[:ntrain,::r,::r][:,:s,:s]
    """
        reader.read_field('sol') = 1500, 129, 129
        reader.read_field('sol')[:ntrain,::r,::r] = 1400, 43, 43
        y_train = reader.read_field('sol')[:ntrain,::r,::r][:,:s,:s] = 1400, 43, 43
    
    """
    x_test = reader.read_field('coeff')[-ntest:,::r,::r][:,:s,:s]
    y_test = reader.read_field('sol')[-ntest:,::r,::r][:,:s,:s]
    """
        x_test = 100, 43, 43
        y_test = 100, 43, 43
    """
    x_normalizer = UnitGaussianNormalizer(x_train)
    x_train = x_normalizer.encode(x_train)
    x_test = x_normalizer.encode(x_test)

    y_normalizer = UnitGaussianNormalizer(y_train)
    y_train = y_normalizer.encode(y_train)

    x_train = x_train.reshape(ntrain,s,s,1)
    x_test = x_test.reshape(ntest,s,s,1)
    """ 
        x_train = 1400, 43, 43, 1
        x_test = 100, 43, 43, 1
    """
    train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)
    return x_test, y_test, train_loader, test_loader, y_normalizer


def read_naca_data(data_path, ntrain, ntest, r1, r2, s1, s2, batch_size):
    INPUT_X = data_path+'NACA_Cylinder_X.npy'
    INPUT_Y = data_path+'NACA_Cylinder_Y.npy'
    OUTPUT_Sigma = data_path+'NACA_Cylinder_Q.npy'

    inputX = np.load(INPUT_X)
    inputX = torch.tensor(inputX, dtype=torch.float)
    inputY = np.load(INPUT_Y)
    inputY = torch.tensor(inputY, dtype=torch.float)
    input = torch.stack([inputX, inputY], dim=-1)

    output = np.load(OUTPUT_Sigma)[:, 4]
    output = torch.tensor(output, dtype=torch.float)
    print(input.shape, output.shape)

    x_train = input[:ntrain, ::r1, ::r2][:, :s1, :s2]
    y_train = output[:ntrain, ::r1, ::r2][:, :s1, :s2]
    x_test = input[ntrain:ntrain+ntest, ::r1, ::r2][:, :s1, :s2]
    y_test = output[ntrain:ntrain+ntest, ::r1, ::r2][:, :s1, :s2]
    x_train = x_train.reshape(ntrain, s1, s2, 2)
    x_test = x_test.reshape(ntest, s1, s2, 2)

    train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train), batch_size=batch_size,
                                            shuffle=True)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=batch_size,
                                            shuffle=False)
    test_loader2 = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=1,
                                            shuffle=False)


    return x_test, y_test, train_loader, test_loader, test_loader2
        
        
def read_burgers_data(data_path, ntrain, ntest, sub, batch_size):
    dataloader = MatReader(data_path)
    x_data = dataloader.read_field('a')[:,::sub] # x_data = [2048, grid_size]
    y_data = dataloader.read_field('u')[:,::sub]


    # f = h5py.File('/home/noam.koren/multiTS/PDE/data/burgers_v1000_t200_r1024_N2048.mat')

    # # input data [domain_idx,run_idx]
    # x_data = torch.from_numpy(f['input'][:,:].astype(np.float32)).T
    # # output data [domain_idx,t_idx,run_idx]
    # y_data = torch.from_numpy(f['output'][:,-1,:].astype(np.float32)).T

    x_train = x_data[:ntrain,:]
    y_train = y_data[:ntrain,:]
    x_test = x_data[-ntest:,:]
    y_test = y_data[-ntest:,:]

    x_train = x_train[:, :, None]
    x_test = x_test[:, :, None]

    train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train),
                                            batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test),
                                            batch_size=batch_size, shuffle=False)
    return x_test, y_test, train_loader, test_loader


def read_pipe_data(data_path, ntrain, ntest, r1, r2, s1, s2, N, batch_size):
    INPUT_X = data_path + 'Pipe_X.npy'
    INPUT_Y = data_path + 'Pipe_Y.npy'
    OUTPUT_Sigma = data_path + 'Pipe_Q.npy'
    inputX = np.load(INPUT_X)
    inputX = torch.tensor(inputX, dtype=torch.float)
    inputY = np.load(INPUT_Y)
    inputY = torch.tensor(inputY, dtype=torch.float)
    input = torch.stack([inputX, inputY], dim=-1)

    output = np.load(OUTPUT_Sigma)[:, 0]
    output = torch.tensor(output, dtype=torch.float)

    x_train = input[:N][:ntrain, ::r1, ::r2][:, :s1, :s2]
    y_train = output[:N][:ntrain, ::r1, ::r2][:, :s1, :s2]
    x_test = input[:N][-ntest:, ::r1, ::r2][:, :s1, :s2]
    y_test = output[:N][-ntest:, ::r1, ::r2][:, :s1, :s2]
    x_train = x_train.reshape(ntrain, s1, s2, 2)
    x_test = x_test.reshape(ntest, s1, s2, 2)

    train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train), batch_size=batch_size,
                                            shuffle=True)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=batch_size,
                                            shuffle=False)
    test_loader2 = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=1,
                                            shuffle=False)
    return x_test, y_test, train_loader, test_loader, test_loader2


def read_plasticity_data(data_path, ntrain, ntest, r1, r2, s1, s2, t, batch_size):
    reader = MatReader(data_path)
    x_train = reader.read_field('input')[:ntrain, ::r1][:, :s1].reshape(ntrain,s1,1,1,1).repeat(1,1,s2,t,1)
    y_train = reader.read_field('output')[:ntrain, ::r1, ::r2][:, :s1, :s2]
    reader.load_file(data_path)
    x_test = reader.read_field('input')[-ntest:, ::r1][:, :s1].reshape(ntest,s1,1,1,1).repeat(1,1,s2,t,1)
    y_test = reader.read_field('output')[-ntest:, ::r1, ::r2][:, :s1, :s2]
    print(x_train.shape, y_train.shape)

    train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train), batch_size=batch_size,
                                            shuffle=True)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=batch_size,
                                            shuffle=False)
    return x_test, y_test, train_loader, test_loader

    
def read_elasticity_data(data_path, ntrain=1000, ntest=200, batch_size=5):
    PATH = '..'
    PATH_Sigma = f'{data_path}Random_UnitCell_sigma_10.npy'
    PATH_XY = f'{data_path}Random_UnitCell_XY_10.npy'
    PATH_rr = f'{data_path}Random_UnitCell_rr_10.npy'

    # Load and preprocess inputs
    input_rr = np.load(PATH_rr)                              # shape: [M, N]
    input_rr = torch.tensor(input_rr, dtype=torch.float).permute(1, 0)  # [N, M]
    input_s = np.load(PATH_Sigma)
    input_s = torch.tensor(input_s, dtype=torch.float).permute(1, 0).unsqueeze(-1)  # [N, M, 1]
    input_xy = np.load(PATH_XY)
    input_xy = torch.tensor(input_xy, dtype=torch.float).permute(2, 0, 1)  # [N, 2, M]
    input_xy = input_xy.permute(0, 2, 1)  # → [N, M, 2]

    input_rr = input_rr.unsqueeze(-1)     # [N, M, 1]
    input_cat = torch.cat([input_xy, input_rr], dim=-1)  # [N, M, 3]

    x_train = input_cat[:ntrain]
    x_test = input_cat[-ntest:]
    y_train = input_s[:ntrain]
    y_test = input_s[-ntest:]

    train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)

    print("x_train:", x_train.shape, "y_train:", y_train.shape)
    return x_train, y_train, x_test, y_test, train_loader, test_loader


def read_darcy_data(data_path, ntrain, ntest, sub, h, batch_size=20):
    train_path = f'{data_path}piececonst_r421_N1024_smooth1.mat'
    test_path = f'{data_path}piececonst_r421_N1024_smooth2.mat'
    
    reader = MatReader(train_path)
    x_train = reader.read_field('coeff')[:ntrain,::sub,::sub][:,:h,:h]
    y_train = reader.read_field('sol')[:ntrain,::sub,::sub][:,:h,:h]

    reader.load_file(test_path)
    x_test = reader.read_field('coeff')[:ntest,::sub,::sub][:,:h,:h]
    y_test = reader.read_field('sol')[:ntest,::sub,::sub][:,:h,:h]

    x_normalizer = UnitGaussianNormalizer(x_train)
    x_train = x_normalizer.encode(x_train)
    x_test = x_normalizer.encode(x_test)

    y_normalizer = UnitGaussianNormalizer(y_train)
    y_train = y_normalizer.encode(y_train)

    x_train = x_train.reshape(ntrain,h,h,1)
    x_test = x_test.reshape(ntest,h,h,1)

    train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train),
                                            batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test),
                                            batch_size=batch_size, shuffle=False)
    return x_test, y_test, train_loader, test_loader, y_normalizer

 
def read_navier_stokes_data(data_path, ntrain, ntest, sub, h, T_in, T, batch_size):
    reader = MatReader(data_path)
    data = reader.read_field('u')
    train_a = data[:ntrain,::sub,::sub,:T_in]
    train_u = data[:ntrain,::sub,::sub,T_in:T+T_in]

    test_a = data[-ntest:,::sub,::sub,:T_in]
    test_u = data[-ntest:,::sub,::sub,T_in:T+T_in]

    a_normalizer = UnitGaussianNormalizer(train_a)
    train_a = a_normalizer.encode(train_a)
    test_a = a_normalizer.encode(test_a)

    y_normalizer = UnitGaussianNormalizer(train_u)
    train_u = y_normalizer.encode(train_u)

    train_a = train_a.reshape(ntrain,h,h,1,T_in).repeat([1,1,1,T,1])
    test_a = test_a.reshape(ntest,h,h,1,T_in).repeat([1,1,1,T,1])

    train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(train_a, train_u),
                                            batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(test_a, test_u),
                                            batch_size=batch_size, shuffle=False)
    
    return test_a, test_u, train_loader, test_loader, y_normalizer
  

def read_darcy2d_data(data_path="/u/noamkoren/SVDNO/data/darcy/2D_DarcyFlow_beta1_0_Train.hdf5", batch_size=16,
                      initial_step=1, reduced_resolution=1, reduced_resolution_t=1,
                      reduced_batch=1, test_ratio=0.1):
 
    with h5py.File(data_path, 'r') as f:
        u = np.array(f['tensor'], dtype=np.float32)  # shape: [n, t=1, x, y]
        nu = np.array(f['nu'], dtype=np.float32)     # shape: [n, 1, x, y] or [n, x, y]

        u = u[::reduced_batch, :, ::reduced_resolution, ::reduced_resolution]
        u = np.transpose(u, (0, 2, 3, 1))  # → [n, x, y, t]
        
        if len(nu.shape) == 4:
            nu = nu[::reduced_batch, :, ::reduced_resolution, ::reduced_resolution]
            nu = np.transpose(nu, (0, 2, 3, 1))  # → [n, x, y, 1]
        elif len(nu.shape) == 3:
            nu = nu[::reduced_batch, ::reduced_resolution, ::reduced_resolution]
            nu = np.expand_dims(nu, axis=-1)  # → [n, x, y, 1]
        else:
            raise ValueError(f"Unexpected shape of 'nu': {nu.shape}")

    # Trim solution to initial step, and add channel dim
    data_x = torch.tensor(nu[:, :, :, :initial_step], dtype=torch.float32) # shape: [n, x, y, 1]
    data_y = torch.tensor(u[:, :, :, :], dtype=torch.float32).squeeze(-1)              # shape: [n, x, y]

    total_samples = data_x.shape[0]
    test_split_idx = int(total_samples * (1 - test_ratio))

    x_train = data_x[:test_split_idx]
    y_train = data_y[:test_split_idx]
    x_test = data_x[test_split_idx:]
    y_test = data_y[test_split_idx:]

    train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train),
                                               batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test),
                                              batch_size=batch_size, shuffle=False, drop_last=False)

    return x_train, x_test, y_test, train_loader, test_loader


def read_dr_data(file_path="/u/noamkoren/SVDNO/data/df/ReacDiff_Nu0.5_Rho1.0.hdf5", 
                 batch_size=50,
                initial_step=1,
                reduced_resolution=1,
                reduced_resolution_t=1,
                reduced_batch=1,
                test_ratio=0.1):
    
    with h5py.File(file_path, 'r') as f:
        assert 'tensor' in f.keys(), "'tensor' key missing in file"

        # Load data
        _data = np.array(f['tensor'], dtype=np.float32)
        nt = min(_data.shape[1], f['t-coordinate'].shape[0]) if 't-coordinate' in f else 1

        _data = _data[::reduced_batch, ::reduced_resolution_t, ::reduced_resolution]  # downsample
        _data = np.transpose(_data[:, :, :], (0, 2, 1))  # → [n, x, t]
        data = _data[:, :, :, None]  # → [n, x, t, 1]

        x = np.array(f['x-coordinate'], dtype='f')
        t = np.array(f['t-coordinate'], dtype='f')[:nt] if 't-coordinate' in f else np.array([0], dtype='f')

        x = torch.tensor(x, dtype=torch.float)
        t = torch.tensor(t, dtype=torch.float)

        X, T = torch.meshgrid(x, t, indexing='ij')  # [x, t]
        grid = torch.stack((X, T), dim=-1)[::reduced_resolution, ::reduced_resolution_t]  # [x//rr, t//rrt, 2]

    data = torch.tensor(data, dtype=torch.float32)  # [n, x, t, 1]
    total_samples = data.shape[0]
    split_idx = int(total_samples * (1 - test_ratio))

    # Inputs: first t steps; Outputs: full sequence
    x_all = data[:, :, :initial_step, :].squeeze(-1)  # [n, x, initial_step, 1]
    y_all = data.squeeze(-1)  # [n, x, t, 1]

    x_train = x_all[:split_idx]
    y_train = y_all[:split_idx]
    x_test = x_all[split_idx:]
    y_test = y_all[split_idx:]

    train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train),
                              batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test),
                             batch_size=batch_size, shuffle=False, drop_last=False)

    return x_train, x_test, y_test, train_loader, test_loader


def read_ds_data(
    file_path="/u/noamkoren/SVDNO/data/ds/1D_diff-sorp_NA_NA.h5",
    batch_size=50,
    initial_step=1,
    reduced_resolution=4,
    reduced_resolution_t=1,
    reduced_batch=1,
    test_ratio=0.1,
):
    with h5py.File(file_path, 'r') as f:
        seed_list = sorted(f.keys())[::reduced_batch]
        sample = f[seed_list[0]]
        grid_x = np.array(sample['grid']['x'])
        grid_t = np.array(sample['grid']['t'])
        data_shape = sample['data'].shape  # [t, x, 1]
        dim = len(data_shape) - 2

        # Create grid (only for return/debug)
        x = torch.tensor(grid_x, dtype=torch.float)
        t = torch.tensor(grid_t, dtype=torch.float)
        X, T = torch.meshgrid(x, t, indexing='ij')

        # Read all usable seeds
        data_list = []
        for seed in seed_list:
            try:
                d = np.array(f[seed]['data'], dtype='f')  # [t, x, 1]
                d = torch.tensor(d).permute(1, 0, 2)  # [x, t, 1]
                d = d[::reduced_resolution, ::reduced_resolution_t]  # [x//rr, t//rrt, 1]
                data_list.append(d)
            except Exception as e:
                print(f"[WARNING] skipping {seed}: {e}")

    # Stack all samples
    data = torch.stack(data_list).squeeze(-1)   # [n, x, t]
    total_samples = data.shape[0]
    split_idx = int(total_samples * (1 - test_ratio))

    x_all = data[:, :, :initial_step] # [n, x, initial_step]
    y_all = data # [n, x, t, 1]

    x_train = x_all[:split_idx]
    y_train = y_all[:split_idx]
    x_test = x_all[split_idx:]
    y_test = y_all[split_idx:]

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False, drop_last=False)

    return x_train, x_test, y_test, train_loader, test_loader


def read_single_data(
    file_path, 
    batch_size=50,
    initial_step=1,
    reduced_resolution=1,
    reduced_resolution_t=1,
    reduced_batch=1,
    test_ratio=0.1):
    
    with h5py.File(file_path, 'r') as f:
        assert 'tensor' in f.keys(), "'tensor' key missing in file"

        # Load data
        _data = np.array(f['tensor'], dtype=np.float32)
        nt = min(_data.shape[1], f['t-coordinate'].shape[0]) if 't-coordinate' in f else 1
        
        dim = 2 if 'y-coordinate' in f.keys() else 1  # 1-D or 2-D spatial

        if dim == 1:
            # 1D case: [n, t, x]
            _data = _data[::reduced_batch, ::reduced_resolution_t, ::reduced_resolution]  # downsample
            _data = np.transpose(_data[:, :, :], (0, 2, 1))  # → [n, x, t]
            data = _data[:, :, :, None]  # → [n, x, t, 1]
            
            # Coordinates
            x = np.array(f['x-coordinate'], dtype='f')
            t = np.array(f['t-coordinate'], dtype='f')[:nt] if 't-coordinate' in f else np.array([0], dtype='f')

            x = torch.tensor(x, dtype=torch.float)
            t = torch.tensor(t, dtype=torch.float)
            
            
            X, T = torch.meshgrid(x, t, indexing='ij')  # [x, t]
            grid = torch.stack((X, T), dim=-1)[::reduced_resolution, ::reduced_resolution_t]  # [x//rr, t//rrt, 2]

        

        else:   
            # 2D case: [n, t, x, y]
            _data = _data[::reduced_batch, ::reduced_resolution_t, ::reduced_resolution, ::reduced_resolution]  # downsample
            _data = np.transpose(_data[:, :, :, :], (0, 2, 3, 1))  # → [n, x, y, t]
            data = _data[:, :, :, :, None]  # → [n, x, y, t, 1]
            
            x = np.array(f['x-coordinate'], dtype='f')
            y = np.array(f['y-coordinate'], dtype='f')
            t = np.array(f['t-coordinate'], dtype='f')[:nt] if 't-coordinate' in f else np.array([0], dtype='f')

            x = torch.tensor(x, dtype=torch.float)
            y = torch.tensor(y, dtype=torch.float)
            t = torch.tensor(t, dtype=torch.float)
            
        
            X, Y, T = torch.meshgrid(x, y, t, indexing="ij")
            grid = torch.stack((X, Y, T), dim=-1)[::reduced_resolution, ::reduced_resolution, ::reduced_resolution_t]  # [x//rr, t//rrt, 2]


            
    data = torch.tensor(data, dtype=torch.float32)  # [n, x, t, 1]
    total_samples = data.shape[0]
    split_idx = int(total_samples * (1 - test_ratio))

    # Inputs: first t steps; Outputs: full sequence
    if dim == 1:
        x_all = data[:, :, :initial_step, :].squeeze(-1)   # [n, x, initial_step, 1]
    else:
        x_all = data[:, :, :, :initial_step, :].squeeze(-1)   # [n, x, y, initial_step, 1]
    y_all = data.squeeze(-1)  # [n, x, t]

    x_train = x_all[:split_idx]
    y_train = y_all[:split_idx]
    x_test = x_all[split_idx:]
    y_test = y_all[split_idx:]

    train_loader = DataLoader(TensorDataset(x_train, y_train),
                              batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test),
                             batch_size=batch_size, shuffle=False, drop_last=False)

    return x_train, x_test, y_test, train_loader, test_loader


def read_single_data_one_step(
    file_path, 
    batch_size=50,
    initial_step=1,
    reduced_resolution=1,
    reduced_resolution_t=1,
    reduced_batch=1,
    test_ratio=0.1):
    
    with h5py.File(file_path, 'r') as f:
        assert 'tensor' in f.keys(), "'tensor' key missing in file"

        # Load data
        _data = np.array(f['tensor'], dtype=np.float32)
        nt = min(_data.shape[1], f['t-coordinate'].shape[0]) if 't-coordinate' in f else 1
        
        dim = 2 if 'y-coordinate' in f.keys() else 1  # 1-D or 2-D spatial

        if dim == 1:
            # 1D case: [n, t, x]
            _data = _data[::reduced_batch, ::reduced_resolution_t, ::reduced_resolution]  # downsample
            _data = np.transpose(_data[:, :, :], (0, 2, 1))  # → [n, x, t]
            data = _data[:, :, :, None]  # → [n, x, t, 1]
            
            # Coordinates
            x = np.array(f['x-coordinate'], dtype='f')
            t = np.array(f['t-coordinate'], dtype='f')[:nt] if 't-coordinate' in f else np.array([0], dtype='f')

            x = torch.tensor(x, dtype=torch.float)
            t = torch.tensor(t, dtype=torch.float)
            
            
            X, T = torch.meshgrid(x, t, indexing='ij')  # [x, t]
            grid = torch.stack((X, T), dim=-1)[::reduced_resolution, ::reduced_resolution_t]  # [x//rr, t//rrt, 2]

        

        else:   
            # 2D case: [n, t, x, y]
            _data = _data[::reduced_batch, ::reduced_resolution_t, ::reduced_resolution, ::reduced_resolution]  # downsample
            _data = np.transpose(_data[:, :, :, :], (0, 2, 3, 1))  # → [n, x, y, t]
            data = _data[:, :, :, :, None]  # → [n, x, y, t, 1]
            
            x = np.array(f['x-coordinate'], dtype='f')
            y = np.array(f['y-coordinate'], dtype='f')
            t = np.array(f['t-coordinate'], dtype='f')[:nt] if 't-coordinate' in f else np.array([0], dtype='f')

            x = torch.tensor(x, dtype=torch.float)
            y = torch.tensor(y, dtype=torch.float)
            t = torch.tensor(t, dtype=torch.float)
            
        
            X, Y, T = torch.meshgrid(x, y, t, indexing="ij")
            grid = torch.stack((X, Y, T), dim=-1)[::reduced_resolution, ::reduced_resolution, ::reduced_resolution_t]  # [x//rr, t//rrt, 2]


            
    data = torch.tensor(data, dtype=torch.float32)  # [n, x, t, 1]
    total_samples = data.shape[0]
    split_idx = int(total_samples * (1 - test_ratio))
    # Inputs: timestep 0; Outputs: timestep 1
    if dim == 1:
        # data: [n, x, t, 1]
        assert data.shape[2] > 1, "Need at least two time steps (t >= 2) for timestep 1 target."

        # x = u(x, t0)  -> keep time dim of size 1
        x_all = data[:, :, 0:1, :].squeeze(-1)      # [n, x, 1]

        # y = u(x, t1)  -> also keep time dim of size 1
        y_all = data[:, :, 1:2, :].squeeze(-1)      # [n, x, 1]

    else:
        # data: [n, x, y, t, 1]
        assert data.shape[3] > 1, "Need at least two time steps (t >= 2) for timestep 1 target."

        # x = u(x, y, t0)  -> [n, x, y, 1]
        x_all = data[:, :, :, 0:1, :].squeeze(-1)   # [n, x, y, 1]

        # y = u(x, y, t1)  -> [n, x, y, 1]
        y_all = data[:, :, :, 1:2, :].squeeze(-1)   # [n, x, y, 1]

    total_samples = data.shape[0]
    split_idx = int(total_samples * (1 - test_ratio))

    x_train = x_all[:split_idx]
    y_train = y_all[:split_idx]
    x_test = x_all[split_idx:]
    y_test = y_all[split_idx:]

    train_loader = DataLoader(TensorDataset(x_train, y_train),
                              batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test),
                             batch_size=batch_size, shuffle=False, drop_last=False)

    return x_train, x_test, y_test, train_loader, test_loader


def read_mult_data(
    file_path: str,
    batch_size: int       = 50,
    initial_step: int     = 1,
    reduced_resolution: int      = 1,
    reduced_resolution_t: int    = 1,
    reduced_batch: int    = 1,
    test_ratio: float     = 0.1,
):
    """
    Load a *multi-seed* DeepONet data set from a PDEBench-style HDF5 file
    and return ready-to-use train/test DataLoaders plus the raw tensors.

    Parameters
    ----------
    file_name, saved_folder : str
        Path parts for the HDF5 file (full path = saved_folder+file_name).
    batch_size : int
        Loader mini-batch size.
    initial_step : int
        How many leading time frames are exposed to the network as "input".
    reduced_resolution, reduced_resolution_t, reduced_batch : int
        Spatial, temporal and seed down-sampling factors.
    test_ratio : float
        Fraction of seeds reserved for testing.

    Returns
    -------
    x_train, x_test, y_test : torch.Tensor
        Raw tensors after all slicing.  Shapes:
          *1-D space*   –  `[N, X//r, initial_step, 1]`, `[N_test, …]`, `[N_test, X//r, T//rt, 1]`
          *2-D space*   –  `[N, X//r, Y//r, initial_step, 1]`, …
          *3-D space*   –  `[N, X//r, Y//r, Z//r, initial_step, 1]`, 
    grid : torch.Tensor
        Coordinate grid after the same down-sampling.  Shape `[X//r, T//rt, 2]` or
        `[X//r, Y//r, T//rt, 3]` or
        `[X//r, Y//r, Z//r, T//rt, 4]`.
    train_loader, test_loader : DataLoader
        Shuffled training loader and deterministic test loader.
    """

    # ---------  inspect metadata & build coordinate grid -----------
    with h5py.File(file_path, "r") as f:
        all_seeds   = sorted(f.keys())[::reduced_batch]
        first_group = f[all_seeds[0]]

        data_shape  = first_group["data"].shape           # (T, X[,Y], v)
        dim         = len(data_shape) - 2                 # 1-D or 2-D spatial
        T_full      = data_shape[0]

        grid_x = first_group["grid"]["x"][()]
        grid_t = first_group["grid"]["t"][()]
        nt     = T_full // reduced_resolution_t

        if dim == 1:
            x = torch.tensor(grid_x, dtype=torch.float)
            t = torch.tensor(grid_t[:T_full], dtype=torch.float)
            X, T = torch.meshgrid(x, t, indexing="ij")
        if dim == 2:                                           # 2-D
            grid_y = first_group["grid"]["y"][()]
            x  = torch.tensor(grid_x, dtype=torch.float)
            y  = torch.tensor(grid_y, dtype=torch.float)
            t  = torch.tensor(grid_t[:T_full], dtype=torch.float)
            X, Y, T = torch.meshgrid(x, y, t, indexing="ij")
        if dim == 3:                                           # 3-D
            grid_y = first_group["grid"]["y"][()]
            grid_z = first_group["grid"]["z"][()]
            x  = torch.tensor(grid_x, dtype=torch.float)
            y  = torch.tensor(grid_y, dtype=torch.float)
            z  = torch.tensor(grid_z, dtype=torch.float)
            t  = torch.tensor(grid_t[:T_full], dtype=torch.float)
            X, Y, Z, T = torch.meshgrid(x, y, z, t, indexing="ij")

    # ---------------  load every seed into memory ------------------
    x_list, y_list = [], []
    with h5py.File(file_path, "r") as f:
        for seed in all_seeds:
            dat = torch.tensor(f[seed]["data"][()], dtype=torch.float)  # (T, X[,Y], v)
            # → [X[,Y], T, v]
            perm = list(range(1, len(dat.shape)-1)) + [0, len(dat.shape)-1]
            dat  = dat.permute(*perm)

            if dim == 1:
                dat = dat[::reduced_resolution, ::reduced_resolution_t]          # [X//r, T//rt, v]
            if dim == 2:
                dat = dat[
                    ::reduced_resolution,
                    ::reduced_resolution,
                    ::reduced_resolution_t,
                ]                                                                 # [X//r, Y//r, T//rt, v]
            if dim == 3:
                dat = dat[
                    ::reduced_resolution,
                    ::reduced_resolution,
                    ::reduced_resolution,
                    ::reduced_resolution_t,
                ]                                                                 # [X//r, Y//r, Z//r, T//rt, v]

            x_list.append(dat[..., :initial_step, :])   # input slice
            y_list.append(dat)                         # full trajectory

    x_all = torch.stack(x_list).squeeze(-1)   # [N_seeds, spatial..., initial_step, v]
    y_all = torch.stack(y_list).squeeze(-1)    # [N_seeds, spatial..., T//rt, v]

    # ---------------  train / test split ---------------------------
    N        = x_all.shape[0]
    split    = int(N * (1 - test_ratio))
    x_train, y_train = x_all[:split], y_all[:split]
    x_test,  y_test  = x_all[split:], y_all[split:]

    train_loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(x_test, y_test),  batch_size=batch_size, shuffle=False, drop_last=False
    )

    return x_train, x_test, y_test, train_loader, test_loader


def read_mult_data_one_step(
    file_path: str,
    batch_size: int       = 50,
    initial_step: int     = 1,
    reduced_resolution: int      = 1,
    reduced_resolution_t: int    = 1,
    reduced_batch: int    = 1,
    test_ratio: float     = 0.1,
):
    with h5py.File(file_path, "r") as f:
        all_seeds   = sorted(f.keys())[::reduced_batch]
        first_group = f[all_seeds[0]]

        data_shape  = first_group["data"].shape           # (T, X[,Y], v)
        dim         = len(data_shape) - 2                 # 1-D, 2-D, or 3-D spatial
        T_full      = data_shape[0]

        grid_x = first_group["grid"]["x"][()]
        grid_t = first_group["grid"]["t"][()]
        nt     = T_full // reduced_resolution_t

        if dim == 1:
            x = torch.tensor(grid_x, dtype=torch.float)
            t = torch.tensor(grid_t[:T_full], dtype=torch.float)
            X, T = torch.meshgrid(x, t, indexing="ij")
        if dim == 2:
            grid_y = first_group["grid"]["y"][()]
            x  = torch.tensor(grid_x, dtype=torch.float)
            y  = torch.tensor(grid_y, dtype=torch.float)
            t  = torch.tensor(grid_t[:T_full], dtype=torch.float)
            X, Y, T = torch.meshgrid(x, y, t, indexing="ij")
        if dim == 3:
            grid_y = first_group["grid"]["y"][()]
            grid_z = first_group["grid"]["z"][()]
            x  = torch.tensor(grid_x, dtype=torch.float)
            y  = torch.tensor(grid_y, dtype=torch.float)
            z  = torch.tensor(grid_z, dtype=torch.float)
            t  = torch.tensor(grid_t[:T_full], dtype=torch.float)
            X, Y, Z, T = torch.meshgrid(x, y, z, t, indexing="ij")

    # ---------------  load every seed into memory ------------------
    x_list, y_list = [], []
    with h5py.File(file_path, "r") as f:
        for seed in all_seeds:
            dat = torch.tensor(f[seed]["data"][()], dtype=torch.float)  # (T, X[,Y], v)

            # permute → [X[,Y[,Z]], T, v]
            perm = list(range(1, len(dat.shape)-1)) + [0, len(dat.shape)-1]
            dat  = dat.permute(*perm)

            if dim == 1:
                dat = dat[::reduced_resolution, ::reduced_resolution_t]          # [X//r, T//rt, v]
            if dim == 2:
                dat = dat[
                    ::reduced_resolution,
                    ::reduced_resolution,
                    ::reduced_resolution_t,
                ]                                                                 # [X//r, Y//r, T//rt, v]
            if dim == 3:
                dat = dat[
                    ::reduced_resolution,
                    ::reduced_resolution,
                    ::reduced_resolution,
                    ::reduced_resolution_t,
                ]                                                                 # [X//r, Y//r, Z//r, T//rt, v]

            # --- NEW: use only timestep 0 for x, timestep 1 for y ---
            # dat shape here: [spatial..., T', v]
            assert dat.shape[-2] > 1, "Need at least two time steps after downsampling."

            x_list.append(dat[..., 0:1, :])   # [spatial..., 1, v]  (t = 0)
            y_list.append(dat[..., 1:2, :])   # [spatial..., 1, v]  (t = 1)

    # stack seeds and drop the v-channel dimension, keep the time dim
    x_all = torch.stack(x_list).squeeze(-1)   # [N_seeds, spatial..., 1]
    y_all = torch.stack(y_list).squeeze(-1)   # [N_seeds, spatial..., 1]

    # ---------------  train / test split ---------------------------
    N        = x_all.shape[0]
    split    = int(N * (1 - test_ratio))
    x_train, y_train = x_all[:split], y_all[:split]
    x_test,  y_test  = x_all[split:], y_all[split:]

    train_loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(x_test, y_test),  batch_size=batch_size, shuffle=False, drop_last=False
    )

    return x_train, x_test, y_test, train_loader, test_loader


import sys
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

sys.path.append(f'/u/noamkoren/SVDNO/')
from utils import MatReader, UnitGaussianNormalizer

def get_syntatic_stu_data(num_samples=1000, n=256, alpha=0.5, train_ratio=0.8, batch_size=50):
    def create_data(num_samples=1000, n=256, alpha=0.5):  
        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        dy = y[1] - y[0]

        def kernel_matrix(alpha, x, y):
            """Returns full (n x n) kernel matrix with K_ij = α^{x_i + y_j}"""
            X, Y = np.meshgrid(x, y, indexing='ij')  # shape (n, n)
            return alpha ** (X + Y)

        def sample_a(n):
            # Random smooth function (e.g., Fourier basis)
            coeffs = np.random.randn(5)
            basis = [np.sin((i + 1) * np.pi * y) for i in range(5)]
            a = sum(c * b for c, b in zip(coeffs, basis))
            return a

        K = kernel_matrix(alpha, x, y)  # (n, n)

        A = []  # Inputs
        U = []  # Outputs

        for _ in range(num_samples):
            a = sample_a(n)           # (n,)
            u = K @ a * dy            # integral approximation
            A.append(a)
            U.append(u)

        A = np.stack(A)  # shape: (num_samples, n)
        U = np.stack(U)  # shape: (num_samples, n)

        return A, U

    def split_data(A, U, train_ratio=0.8):
        num_samples = A.shape[0]
        indices = np.arange(num_samples)
        np.random.shuffle(indices)

        train_size = int(num_samples * train_ratio)
        train_indices = indices[:train_size]
        test_indices = indices[train_size:]

        A_train, U_train = A[train_indices], U[train_indices]
        A_test, U_test = A[test_indices], U[test_indices]

        # Convert to torch tensors and add channel dimension
        A_train = torch.tensor(A_train, dtype=torch.float32).unsqueeze(-1)  # (N, n, 1)
        U_train = torch.tensor(U_train, dtype=torch.float32).unsqueeze(-1)
        A_test = torch.tensor(A_test, dtype=torch.float32).unsqueeze(-1)
        U_test = torch.tensor(U_test, dtype=torch.float32).unsqueeze(-1)

        return A_train, U_train, A_test, U_test

    def get_data_loaders(A_train, U_train, A_test, U_test, batch_size=50):
        train_loader = DataLoader(TensorDataset(A_train, U_train),
                                  batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(TensorDataset(A_test, U_test),
                                 batch_size=batch_size, shuffle=False, drop_last=False)
        return train_loader, test_loader

    A, U = create_data(num_samples=num_samples, n=n, alpha=alpha)
    A_train, U_train, A_test, U_test = split_data(A, U, train_ratio=train_ratio)

    train_loader, test_loader = get_data_loaders(A_train, U_train, A_test, U_test, batch_size=batch_size)

    return A_train, A_test, U_test, train_loader, test_loader
