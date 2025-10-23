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
sys.path.append("/u/noamkoren/SVDNO/baselines/fno/")
from fno import *
from train_baseline import *

random_seed = 5
print(random_seed)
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
learning_rate = 0.0001
epochs = 500
step_size = 50
gamma = 0.5

grid_range = 1
in_channel = 2   # (a(x, y), x, t) for this case
grid_size = 256
in_dim = 1
out_dim = 1
loss_type = 'l2'
initial_step=1

x_train, x_test, y_test, train_loader, test_loader = get_syntatic_stu_data(
    num_samples=10000, 
    n=256, 
    alpha=0.5, 
    train_ratio=0.9,
    batch_size=50)

ntrain=x_train.shape[0]
ntest=x_test.shape[0]
grid_size=x_test.shape[1]
print(x_train.shape, x_test.shape, y_test.shape)

model = FNO1d(in_channels=in_channel, out_channels=out_dim,  modes=16, width=64, initial_step=initial_step).to(device)


train_and_test_grid(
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
    device=device, 
    )
                   


"""
 bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32 -o /u/noamkoren/SVDNO/baselines/fno/syn_fno.txt python -u /u/noamkoren/SVDNO/syntatic_data/fno1d_syn.py
"""