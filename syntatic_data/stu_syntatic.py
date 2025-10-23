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
from read_data import get_syntatic_stu_data

sys.path.append("/u/noamkoren/SVDNO/baselines/")
sys.path.append("/u/noamkoren/SVDNO/baselines/spectral/")
from stu import *
from train_baseline import *


import argparse  

parser = argparse.ArgumentParser()
parser.add_argument("--random_seed", type=int, default=0)
parser.add_argument("--num_eigenfunctions", type=int, default=2)
parser.add_argument("--lifting_dim", type=int, default=24)
parser.add_argument("--kernel_layers", type=int, default=1)
parser.add_argument("--learning_rate", type=float, default=0.0001)
parser.add_argument("--step_size", type=int, default=50)
parser.add_argument("--gamma", type=float, default=0.7)
args = parser.parse_args()

num_eigenfunctions = args.num_eigenfunctions
lifting_dim = args.lifting_dim
kernel_layers = args.kernel_layers
random_seed = args.random_seed
learning_rate = args.learning_rate
step_size = args.step_size
gamma = args.gamma

torch.manual_seed(random_seed)
np.random.seed(random_seed)
import random
random.seed(random_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(random_seed)
device = ('cuda' if torch.cuda.is_available() else 'cpu')
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

data_path  = "/u/noamkoren/SVDNO/data/ds/ds.hdf5"
data_name = 'syntatic'

batch_size = 50
epochs = 500

grid_range = 1
in_channel = 2   # (a(x), x, t) for this case
grid_size = 256
in_dim = 1
out_dim = 1     # (u(x), x, 1)
loss_type = 'l2'


x_train, x_test, y_test, train_loader, test_loader = get_syntatic_stu_data(
    num_samples=1000, 
    n=256, 
    alpha=0.5, 
    train_ratio=0.9,
    batch_size=50)

ntrain=x_train.shape[0]
ntest=x_test.shape[0]
grid_size=x_test.shape[1]
print(x_train.shape, x_test.shape, y_test.shape)

model = STU1d(num_eigenfunctions=num_eigenfunctions, lifting_dim=lifting_dim, grid_range=grid_range, 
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
    model_name='stu', 
    num_eigenfunctions=num_eigenfunctions, 
    lifting_dim=lifting_dim, 
    last_test_loss=last_test_loss, 
    last_test_lm=last_test_lm,
    learning_rate=learning_rate, 
    kernel_layers=kernel_layers,
    gamma=gamma, 
    step_size=step_size
    )



"""
 bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32 -o /u/noamkoren/SVDNO/baselines/spectral/syn_stu.txt python -u /u/noamkoren/SVDNO/syntatic_data/stu_syntatic.py
"""