import numpy as np
import torch
import sys
import argparse
sys.path.append('/u/noamkoren/SiNO/')
from train_model import grid_search_tune_model, build_and_train_model
from read_data import read_burgers_data
from svd1d import SVD1d, MLP1D, MLPGELU1D, LSTM1D, CONV1D, TCN1D

random_seed = 0
torch.manual_seed(random_seed)
np.random.seed(random_seed)

import random
random.seed(random_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(random_seed)
device = ('cuda' if torch.cuda.is_available() else 'cpu')


""" Model configurations """
data_name = 'burgers'
data_path = '/u/noamkoren/SiNO/data/burgers/burgers_data_R10.mat'
ntrain = 1000
ntest = 100

batch_size = 20
learning_rate = 0.001

epochs = 500
step_size = 100   # weight-decay step size
gamma = 0.5      # weight-decay rate

num_eigenfunc = 3      
H = 64           # hidden layer dimensionality
N_H = 3          # number of hidden layers
lifting_dim = 256 # the latent dimensionality


parser = argparse.ArgumentParser()
parser.add_argument("--step_size", type=int, default=100)
parser.add_argument("--gamma", type=int, default=0.5)
parser.add_argument("--num_eigenfunc", type=int, default=3)
parser.add_argument("--N_H", type=int, default=3)
parser.add_argument("--H", type=int, default=64)
parser.add_argument("--lifting_dim", type=int, default=256)
parser.add_argument(
    "--mlp_type",
    type=str,
    default="lstm",                 # current hard-coded choice
    choices=["mlp", "gelu", "lstm", "conv", "tcn"],
    help="Backbone to generate eigenfunctions"
)

args = parser.parse_args()

MLP_TYPES = {
    "mlp":  MLP1D,
    "gelu": MLPGELU1D,
    "lstm": LSTM1D,
    "conv": CONV1D,
    "tcn":  TCN1D,
}

mlp_type = MLP_TYPES[args.mlp_type]


sub = 2**3       # subsampling rate
grid_size = 2**13 // sub # total grid size divided by the subsampling rate
grid_range = 1
in_channel = 2   # (a(x), x) for this case

model_class = SVD1d

loss_type = 'l2'
iterations = epochs*(ntrain//batch_size)

x_test, y_test, train_loader, test_loader = read_burgers_data(data_path, ntrain, ntest, sub, batch_size)

build_and_train_model(
    data_name=data_name, model_class=model_class, 
    x_test=x_test, y_test=y_test, train_loader=train_loader, test_loader=test_loader,
    ntrain=ntrain, ntest=ntest, num_eigenfunc=num_eigenfunc, H=H, N_H=N_H, lifting_dim=lifting_dim, 
    epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, step_size=step_size,  
    gamma=gamma, grid_size=grid_size, in_channel=in_channel, grid_range=grid_range, mlp_type=mlp_type, device=device,
    loss_type=loss_type, random_seed=random_seed
    )

"""
 bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32  -o /u/noamkoren/SiNO/log_files/buregers_lstm.txt python -u /u/noamkoren/SiNO/burgers/svd1d_Burgers.py
"""