import numpy as np
import argparse
import torch
import sys
sys.path.append('/u/noamkoren/SVDNO/')
from utils import *
from train_model import build_and_train_model
from read_data import read_single_data
from svd2d import SVD2d, MLP2D


parser = argparse.ArgumentParser()
parser.add_argument("--random_seed", type=int, default=0)
parser.add_argument("--num_eigenfunc", type=int, default=4)
parser.add_argument("--N_H", type=int, default=3)
parser.add_argument("--H", type=int, default=64)
parser.add_argument("--lifting_dim", type=int, default=512)
parser.add_argument("--kernel_layers", type=int, default=4)
args = parser.parse_args()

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

model_class = SVD2d
mlp_type = MLP2D
loss_type = 'l2'
device = 'cuda' if torch.cuda.is_available() else 'cpu'


num_eigenfunc = args.num_eigenfunc
N_H = args.N_H
H = args.H
lifting_dim = args.lifting_dim
kernel_layers = args.kernel_layers


x_train, x_test, y_test, train_loader, test_loader = read_single_data(
    file_path=data_path, 
    batch_size=batch_size,
    initial_step=1,
    reduced_resolution=1,
    reduced_resolution_t=1,
    reduced_batch=1,
    test_ratio=0.1)
    
    
ntrain=x_train.shape[0]
ntest=x_test.shape[0]

grid_size=(x_test.shape[1], x_test.shape[2])  # Assuming square grid for 2D data

in_dim=x_test.shape[-1]
out_dim=y_test.shape[-1]

print(x_train.shape, x_test.shape, y_test.shape)

proc = psutil.Process(os.getpid())
log_mem("startup", proc)

build_and_train_model(
    data_name=data_name,
    model_class=model_class,
    x_test=x_test,
    y_test=y_test,
    train_loader=train_loader,
    test_loader=test_loader,
    ntrain=ntrain,
    ntest=ntest,
    num_eigenfunc=num_eigenfunc,
    H=H,
    N_H=N_H,
    lifting_dim=lifting_dim,
    epochs=epochs,
    batch_size=batch_size,
    learning_rate=learning_rate,
    step_size=step_size,
    gamma=gamma,
    grid_size=grid_size,
    in_channel=in_channel,
    grid_range=grid_range,
    device=device,
    loss_type=loss_type,
    kernel_layers=kernel_layers,
    y_normalizer=None,
    mlp_type=mlp_type,
    in_dim=in_dim, 
    out_dim=out_dim,
    random_seed=random_seed
)
log_mem("end", proc)

"""
 bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32  -o /u/noamkoren/SVDNO/ac2_svd.txt python -u /u/noamkoren/SVDNO/ac2/svd2d_ac2.py


bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/ac2d_svd_5_64.txt \
  python -u /u/noamkoren/SVDNO/ac2/svd2d_ac2.py\
  --num_eigenfunc 5 \
  --lifting_dim 64
  
  
bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/ac2d_svd_6_64.txt \
  python -u /u/noamkoren/SVDNO/ac2/svd2d_ac2.py\
  --num_eigenfunc 6 \
  --lifting_dim 64
  
  
bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/ac2d_svd_7_64.txt \
  python -u /u/noamkoren/SVDNO/ac2/svd2d_ac2.py\
  --num_eigenfunc 7 \
  --lifting_dim 64
  
  
bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32 \
  -o /u/noamkoren/SVDNO/ac2d_svd_8_64.txt \
  python -u /u/noamkoren/SVDNO/ac2/svd2d_ac2.py\
  --num_eigenfunc 8 \
  --lifting_dim 64
"""