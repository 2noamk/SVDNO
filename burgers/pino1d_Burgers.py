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

sys.path.append("/u/noamkoren/SVDNO/baselines/fno/")
sys.path.append("/u/noamkoren/SVDNO/baselines/")
from fno import *
from train_func import *

random_seed = 0
torch.manual_seed(random_seed)
np.random.seed(random_seed)
import random
random.seed(random_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(random_seed)
device = ('cuda' if torch.cuda.is_available() else 'cpu')
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


data_name = 'burgers'
data_path = '/u/noamkoren/SVDNO/data/burgers/burgers_data_R10.mat'
ntrain = 1000
ntest = 100

batch_size = 50
learning_rate = 0.001
epochs = 500
step_size = 100
gamma = 0.5

sub = 2**3       # subsampling rate
grid_size = 2**13 // sub # total grid size divided by the subsampling rate
grid_range = 1
in_channel = 2   # (a(x), x) for this case
out_dim=1
pino=True
scenario='1D_Burgers'

in_dim=1
loss_type='l2'
reduced_resolution=1
reduced_resolution_t=1
initial_step=1

x_test, y_test, train_loader, test_loader = read_burgers_data(
    data_path=data_path, 
    ntrain=ntrain, 
    ntest=ntest, 
    sub=sub,
    batch_size=batch_size,
    grid_size=grid_size)


ntest=x_test.shape[0]
grid_size=x_test.shape[1]

model = FNO1d(in_channels=in_channel, out_channels=out_dim,  modes=16, width=64, initial_step=initial_step).to(device)

    
last_test_loss = train_and_test(
    model=model, 
    train_loader=train_loader,
    test_loader=test_loader, 
    ntrain=ntrain, 
    ntest=ntest, 
    epochs=epochs,
    batch_size=batch_size,
    learning_rate=learning_rate,
    step_size=step_size, 
    gamma=gamma, 
    in_dim=in_dim,
    out_dim=out_dim,
    loss_type=loss_type,
    grid_size=grid_size,
    device=device, 
    pino=pino, 
    scenario=scenario, 
    reduced_resolution=reduced_resolution, 
    reduced_resolution_t=reduced_resolution_t
    )

torch.cuda.empty_cache()



"""
 bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32  -o /u/noamkoren/SVDNO/baselines/fno/bur_pino.txt python -u /u/noamkoren/SVDNO/burgers/pino1d_Burgers.py
"""