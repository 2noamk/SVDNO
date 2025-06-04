import numpy as np
import torch
import sys
sys.path.append('/u/noamkoren/MNO/')
from utils import *
from train_model import grid_search_tune_model, build_and_train_model
from read_data import read_darcy_data
from svd2d import MNO_Net_Gramm_2D
import argparse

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


""" Model configurations """
data_path = "/u/noamkoren/
 bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32  -o //u/noamkoren/MNO/log_files/darcy.txt python /u/noamkoren/MNO/darcy/svd2d_darcy.py
MNO/data/darcy/"

ntrain = 1000
ntest = 100

batch_size = 5
learning_rate = 0.001

epochs = 1
step_size = 100
gamma = 0.5

modes = 12
width = 32

# num_eigenfunc = 5       
# H = 32           # hidden layer dimensionality
# N_H = 2          # number of hidden layers
# lifting_dim = 32 # the latent dimensionality

parser = argparse.ArgumentParser()
parser.add_argument("--num_eigenfunc", type=int, default=3)
parser.add_argument("--N_H", type=int, default=2)
parser.add_argument("--H", type=int, default=5)
parser.add_argument("--lifting_dim", type=int, default=5)
args = parser.parse_args()

num_eigenfunc = args.num_eigenfunc
N_H = args.N_H
H = args.H
lifting_dim = args.lifting_dim

sub = 5
h = int(((421 - 1) / sub ) + 1) # total grid size divided by the subsampling rate

grid_size_x = h
grid_size_y = h 
grid_size = grid_size_x, grid_size_y

grid_range = 1         # The grid boundary in x and y direction
in_channel = 3   # (a(x, y), x, y) for this case

data_name='darcy'

model_class=MNO_Net_Gramm_2D

loss_type = 'l2'

iterations = epochs*(ntrain//batch_size)

x_test, y_test, train_loader, test_loader, test_loader2 = read_darcy_data(
    data_path, ntrain, ntest, sub, h, batch_size)
   
build_and_train_model(
    data_name=data_name, model_class=model_class, 
    x_test=x_test, y_test=y_test, train_loader=train_loader, test_loader=test_loader,
    ntrain=ntrain, ntest=ntest, 
    num_eigenfunc=num_eigenfunc, 
    H=H, N_H=N_H, 
    lifting_dim=lifting_dim, 
    epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, step_size=step_size,  
    gamma=gamma, grid_size=grid_size, in_channel=in_channel, grid_range=grid_range, device=device,
    loss_type=loss_type, random_seed=random_seed
    )


# parser = argparse.ArgumentParser()
# parser.add_argument("--num_eigenfunc_r1", type=int, default=3)
# parser.add_argument("--num_eigenfunc_r2", type=int, default=10)
# parser.add_argument("--N_H_r1", type=int, default=2)
# parser.add_argument("--N_H_r2", type=int, default=8)
# parser.add_argument("--H_r1", type=int, default=5)
# parser.add_argument("--H_r2", type=int, default=9)
# parser.add_argument("--lifting_dim_r1", type=int, default=5)
# parser.add_argument("--lifting_dim_r2", type=int, default=9)
# args = parser.parse_args()

# num_eigenfunc_r1 = args.num_eigenfunc_r1
# num_eigenfunc_r2 = args.num_eigenfunc_r2
# N_H_r1 = args.N_H_r1
# N_H_r2 = args.N_H_r2
# H_r1 = args.H_r1
# H_r2 = args.H_r2
# lifting_dim_r1 = args.lifting_dim_r1
# lifting_dim_r2 = args.lifting_dim_r2


# grid_search_tune_model(
#             data_name=data_name,
#             model_class=model_class, 
#             x_test=x_test, y_test=y_test,
#             train_loader=train_loader, test_loader=test_loader, 
#             ntrain=ntrain, ntest=ntest,  
#             epochs=epochs, batch_size=batch_size, 
#             learning_rate=learning_rate, step_size=step_size, 
#             gamma=gamma, grid_size=grid_size, 
#             in_channel=in_channel, grid_range=grid_range, 
#             num_eigenfunc_r1=num_eigenfunc_r1, num_eigenfunc_r2=num_eigenfunc_r2, 
#             N_H_r1=N_H_r1, N_H_r2=N_H_r2, 
#             H_r1=H_r1, H_r2=H_r2, lifting_dim_r1=lifting_dim_r1, lifting_dim_r2=lifting_dim_r2,
#             device=device, loss_type=loss_type, 
#             random_seed=random_seed
#             )
