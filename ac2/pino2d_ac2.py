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
sys.path.append("/u/noamkoren/SVDNO/baselines/fno/")
from fno import *
from train_baseline import *


import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--random_seed", type=int, default=0)
args = parser.parse_args()
random_seed = args.random_seed
print(random_seed)
torch.manual_seed(random_seed)
np.random.seed(random_seed)


if torch.cuda.is_available():
    torch.cuda.manual_seed_all(random_seed)
device = ('cuda' if torch.cuda.is_available() else 'cpu')
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


""" Model configurations """
data_path  = "/u/noamkoren/SVDNO/data/ac2d/ac2d.hdf5"
data_name = 'ac2d'

batch_size = 10
learning_rate = 0.001
epochs = 200
step_size = 100
gamma = 0.5

grid_range = 1
in_channel = 3   # (a(x, y), x, y, t) for this case
grid_size_x = 128
grid_size_y = 128
grid_size = (grid_size_x, grid_size_y)
in_dim = 1
out_dim = 101
loss_type = 'l2'
initial_step=1
reduced_resolution=1
reduced_resolution_t=1


pino=True
scenario='2D_Allen-Cahn'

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
print(x_train.shape, x_test.shape, y_test.shape)

model = FNO2d(in_channels=in_channel, out_channels=out_dim, initial_step=initial_step).to(device)

    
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
    pino=True, 
    scenario=scenario,
    reduced_resolution=reduced_resolution, 
    reduced_resolution_t=reduced_resolution_t,
    device=device, 
    )
torch.cuda.empty_cache()



"""
 bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32  -o /u/noamkoren/SVDNO/baselines/fno/ac2_pino.txt python -u /u/noamkoren/SVDNO/ac2/pino2d_ac2.py


bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/baselines/fno/ac2_pino.txt \
  python -u /u/noamkoren/SVDNO/ac2/pino2d_ac2.py \
  --random_seed 0

bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/baselines/fno/ac2_pino.txt \
  python -u /u/noamkoren/SVDNO/ac2/pino2d_ac2.py \
  --random_seed 1

bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/baselines/fno/ac2_pino.txt \
  python -u /u/noamkoren/SVDNO/ac2/pino2d_ac2.py \
  --random_seed 2

bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/baselines/fno/ac2_pino.txt \
  python -u /u/noamkoren/SVDNO/ac2/pino2d_ac2.py \
  --random_seed 3

bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/baselines/fno/ac2_pino.txt \
  python -u /u/noamkoren/SVDNO/ac2/pino2d_ac2.py \
  --random_seed 4

bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/baselines/fno/ac2_pino.txt \
  python -u /u/noamkoren/SVDNO/ac2/pino2d_ac2.py \
  --random_seed 5

bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/baselines/fno/ac2_pino.txt \
  python -u /u/noamkoren/SVDNO/ac2/pino2d_ac2.py \
  --random_seed 6

bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/baselines/fno/ac2_pino.txt \
  python -u /u/noamkoren/SVDNO/ac2/pino2d_ac2.py \
  --random_seed 7

bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/baselines/fno/ac2_pino.txt \
  python -u /u/noamkoren/SVDNO/ac2/pino2d_ac2.py \
  --random_seed 8

bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/baselines/fno/ac2_pino.txt \
  python -u /u/noamkoren/SVDNO/ac2/pino2d_ac2.py \
  --random_seed 9
  """