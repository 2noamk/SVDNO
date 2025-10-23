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

sys.path.append("/u/noamkoren/SVDNO/")
from read_data import read_single_data

sys.path.append("/u/noamkoren/SVDNO/baselines/")
sys.path.append("/u/noamkoren/SVDNO/baselines/spectral/")
from stu_reverse import *
from train_baseline import *


import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--random_seed", type=int, default=0)
parser.add_argument("--num_eigenfunctions", type=int, default=16)
parser.add_argument("--lifting_dim", type=int, default=128)
parser.add_argument("--kernel_layers", type=int, default=4)
parser.add_argument("--learning_rate", type=float, default=0.001)
args = parser.parse_args()

num_eigenfunctions = args.num_eigenfunctions
lifting_dim = args.lifting_dim
kernel_layers = args.kernel_layers
learning_rate = args.learning_rate
random_seed = args.random_seed

torch.manual_seed(random_seed)
np.random.seed(random_seed)
import random
random.seed(random_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(random_seed)
device = ('cuda' if torch.cuda.is_available() else 'cpu')
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"



data_path = "/u/noamkoren/SVDNO/data/ac1d/1D_Allen-Cahn_0.0001_5.hdf5"
data_name = 'ac'

batch_size = 50
epochs = 500
step_size = 100
gamma = 0.5

grid_range = 1
in_channel = 2   # (a(x, y), x, t) for this case
grid_size = 1024
in_dim = 1
out_dim = 101
loss_type = 'l2'
initial_step=1
reduced_resolution=4
reduced_resolution_t=1
reduced_batch=1


x_train, x_test, y_test, train_loader, test_loader = read_single_data(
    file_path=data_path, 
    batch_size=batch_size,
    initial_step=initial_step,
    reduced_resolution=reduced_resolution,
    reduced_resolution_t=reduced_resolution_t,
    reduced_batch=1,
    test_ratio=0.1)

ntrain=x_train.shape[0]
ntest=x_test.shape[0]
grid_size=x_test.shape[1]
print(x_train.shape, x_test.shape, y_test.shape)

model = STUre1d(num_eigenfunctions=num_eigenfunctions, lifting_dim=lifting_dim, grid_range=grid_range, 
              grid_size=grid_size, out_dim=out_dim, stu_layers=kernel_layers, device=device).to(device)


last_test_loss, last_test_lm = train_and_test_grid(
    model=model, 
    train_loader=train_loader,
    test_loader=test_loader, 
    ntrain=ntrain, 
    ntest=ntest, 
    epochs=epochs,
    batch_size=batch_size,
    in_channels=in_channel,
    learning_rate=learning_rate,
    step_size=step_size, 
    gamma=gamma, 
    out_dim=out_dim,
    loss_type=loss_type,
    grid_size=grid_size,
    add_grid=False,
    device=device, 
    )


add_spectral_to_excel(
    data_name=data_name, 
    model_name='stu_re', 
    num_eigenfunctions=num_eigenfunctions, 
    lifting_dim=lifting_dim, 
    last_test_loss=last_test_loss, 
    last_test_lm=last_test_lm,
    learning_rate=learning_rate, 
    kernel_layers=kernel_layers
    )
"""
 bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32 -o /u/noamkoren/SVDNO/baselines/spectral/ac1_sture.txt python -u /u/noamkoren/SVDNO/allen_cahn/sture_ac.py
"""