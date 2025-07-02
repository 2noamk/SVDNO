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

sys.path.append("/u/noamkoren/SVDNO/baselines/mpnn")
from mpnn import *
from train_func_mpnn.py import *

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
loss_type = 'l2'


sys.path.append(f'/u/noamkoren/SVDNO/')

x_test, y_test, train_loader, test_loader = read_burgers_data(
    data_path=data_path, 
    ntrain=ntrain, 
    ntest=ntest, 
    sub=sub,
    batch_size=batch_size,
    grid_size=grid_size)


print(x_test.shape, y_test.shape)

pde = PDE(args["pde_name"],
            variables=args["variables"],
            temporal_domain=eval(args["temporal_domain"]), 
            resolution_t=args["resolution_t"],
            spatial_domain=eval(args["spatial_domain"]),
            resolution=args["resolution"],
            reduced_resolution_t=args["dataset"]["reduced_resolution_t"], 
            reduced_resolution=args["dataset"]["reduced_resolution"]
            )

model = MPNN(in_channels=in_channel, out_channels=1, width=20, pad=9, factor=1, initial_step=1).to(device)

    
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
    in_dim=1,
    out_dim=out_dim,
    loss_type=loss_type,
    grid_size=grid_size,
    device=device,
    )

torch.cuda.empty_cache()



"""
 bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32  -o /u/noamkoren/SVDNO/bur1_uno.txt python -u /u/noamkoren/SVDNO/burgers/uno1d_Burgers.py
"""