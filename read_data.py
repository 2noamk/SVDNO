import numpy as np
import torch

import sys
sys.path.append(f'/u/noamkoren/MNO/')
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

    
