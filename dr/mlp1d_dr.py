# coding=utf-8
import torch
import numpy as np
import os
import sys

sys.path.append("/u/noamkoren/SVDNO/baselines/mlp/")
sys.path.append("/u/noamkoren/SVDNO/baselines/")
from mlp1d import *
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


data_path  = "/u/noamkoren/SVDNO/data/dr/ReacDiff_Nu0.5_Rho1.0.hdf5"
data_name = 'ReacDiff'

batch_size = 50
learning_rate = 0.001
epochs = 500
step_size = 100
gamma = 0.5

grid_range = 1
in_channel = 2   # (a(x, y), x, t) for this case
grid_size = 256
in_dim = 1
out_dim = 101
loss_type = 'l2'
initial_step=1
reduced_resolution=4
reduced_resolution_t=1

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

lifting_dim=512


ntest=x_test.shape[0]
grid_size=x_test.shape[1]

model = MLP1d(lifting_dim, grid_range, grid_size, 
                 kernel_layers=4, out_dim=out_dim, device=device).to(device)

    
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
    reduced_resolution=reduced_resolution, 
    reduced_resolution_t=reduced_resolution_t
    )

torch.cuda.empty_cache()



"""
 bsub -q normal -gpu num=1:mode=exclusive_process -M 40G -n 32  -o /u/noamkoren/SVDNO/baselines/mlp/dr_mlp.txt python -u /u/noamkoren/SVDNO/dr/mlp1d_dr.py
"""