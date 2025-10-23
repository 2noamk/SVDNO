# coding=utf-8
import torch
import numpy as np
import os
import sys

from timeit import default_timer

sys.path.append("/u/noamkoren/SVDNO/")
from read_data import read_mult_data

sys.path.append("/u/noamkoren/SVDNO/baselines/")
sys.path.append("/u/noamkoren/SVDNO/baselines/spectral/")
from sno_multi import *
from train_baseline import *


import argparse  

parser = argparse.ArgumentParser()
parser.add_argument("--random_seed", type=int, default=0)
parser.add_argument("--num_eigenfunctions", type=int, default=24)
parser.add_argument("--lifting_dim", type=int, default=128)
parser.add_argument("--kernel_layers", type=int, default=4)
args = parser.parse_args()

num_eigenfunctions = args.num_eigenfunctions
lifting_dim = args.lifting_dim
kernel_layers = args.kernel_layers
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

data_path  = "/u/noamkoren/SVDNO/data/ds/ds.hdf5"
data_name = 'ReacSorp'

batch_size = 50
learning_rate = 0.001
epochs = 500
step_size = 100
gamma = 0.5

grid_range = 1
in_channel = 2   # (a(x), x, t) for this case
grid_size = 256
in_dim = 1
out_dim = 101     # (u(x), x, 101)
loss_type = 'l2'
initial_step=1
reduced_resolution=4
reduced_resolution_t=1

x_train, x_test, y_test, train_loader, test_loader = read_mult_data(
    file_path=data_path, 
    batch_size=50,
    initial_step=1,
    reduced_resolution=4,
    reduced_resolution_t=1,
    reduced_batch=1,
    test_ratio=0.1)

ntrain=x_train.shape[0]
ntest=x_test.shape[0]
grid_size=x_test.shape[1]
print(x_train.shape, x_test.shape, y_test.shape)

model = SNO_Multi_1d(num_eigenfunctions=num_eigenfunctions, lifting_dim=lifting_dim, grid_range=grid_range, 
              grid_size=grid_size, out_dim=out_dim, num_kernel_layers=kernel_layers, device=device).to(device)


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
    model_name='sno_multi', 
    num_eigenfunctions=num_eigenfunctions, 
    lifting_dim=lifting_dim, 
    last_test_loss=last_test_loss, 
    last_test_lm=last_test_lm,
    learning_rate=learning_rate, 
    kernel_layers=kernel_layers
    )
"""
Noam is inviting you to a scheduled Zoom meeting.

Topic: Noam's Zoom Meeting
Time: Oct 26, 2025 10:00 AM Jerusalem
Join Zoom Meeting
https://technion.zoom.us/j/95347317013

Meeting ID: 953 4731 7013

---

One tap mobile
+13462487799,,95347317013# US (Houston)
+13602095623,,95347317013# US

Join instructions
https://technion.zoom.us/meetings/95347317013/invitations?signature=CkGeMBGES0szTLmDe9rW5VTtAxrXRFbeh9M5ypNUqHY

"""