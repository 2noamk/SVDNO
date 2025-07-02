import numpy as np
import torch
import argparse
import sys
sys.path.append('/u/noamkoren/SVDNO/')
from utils import *
from train_model import build_and_train_model
from read_data import read_naca_data
from svd2d import SVD2d, MLP2D, LSTM2D, CONV2D, TCN2D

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
data_path = "/u/noamkoren/SVDNO/data/airfoil/"

ntrain = 1000
ntest = 200

batch_size = 8
learning_rate = 0.001

epochs = 500
step_size = 100
gamma = 0.5


num_eigenfunc = 5       
H = 32           # hidden layer dimensionality
N_H = 2          # number of hidden layers
lifting_dim = 256 # the latent dimensionality


parser = argparse.ArgumentParser()
parser.add_argument("--step_size", type=int, default=100)
parser.add_argument("--gamma", type=int, default=0.5)
parser.add_argument("--num_eigenfunc", type=int, default=5)
parser.add_argument("--N_H", type=int, default=2)
parser.add_argument("--H", type=int, default=32)
parser.add_argument("--lifting_dim", type=int, default=256)
parser.add_argument(
    "--mlp_type",
    type=str,
    default="conv",                 # current hard-coded choice
    choices=["mlp", "lstm", "conv", "tcn"],
    help="Backbone to generate eigenfunctions"
)

args = parser.parse_args()

MLP_TYPES = {
    "mlp":  MLP2D,
    "lstm": LSTM2D,
    "conv": CONV2D,
    "tcn":  TCN2D,
}

mlp_type = MLP_TYPES[args.mlp_type]



r1 = 1
r2 = 1
s1 = int(((221 - 1) / r1) + 1)
s2 = int(((51 - 1) / r2) + 1)

grid_range = 1
in_channel = 4   # (a(x,y), x, y, q) for this case

grid_size_x = s1
grid_size_y = s2 
grid_size = grid_size_x, grid_size_y

data_name='airfoil'

model_class=SVD2d

loss_type = 'l2'

iterations = epochs*(ntrain//batch_size)

x_test, y_test, train_loader, test_loader, test_loader2 = read_naca_data(data_path, ntrain, ntest, r1, r2, s1, s2, batch_size)
    
build_and_train_model(
    data_name=data_name, model_class=model_class, 
    x_test=x_test, y_test=y_test, train_loader=train_loader, test_loader=test_loader,
    ntrain=ntrain, ntest=ntest, num_eigenfunc=num_eigenfunc, H=H, N_H=N_H, lifting_dim=lifting_dim, 
    epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, step_size=step_size,  
    gamma=gamma, grid_size=grid_size, in_channel=in_channel, grid_range=grid_range, mlp_type=mlp_type, device=device,
    loss_type=loss_type, random_seed=random_seed
    )

