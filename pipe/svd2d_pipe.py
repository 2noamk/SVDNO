import numpy as np
import torch
import sys
sys.path.append('/home/noam.koren/multiTS/PDE/neural_operator/svd_op/')
from utils import *
from train_model import grid_search_tune_model, build_and_train_model
from read_data import read_pipe_data
from svd2d import MNO_Net_Gramm_2D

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
data_path = "/home/noam.koren/multiTS/PDE/data/pipe/"

ntrain = 1000
ntest = 200
N = 1200

batch_size = 20
learning_rate = 0.001

epochs = 1
step_size = 100
gamma = 0.5

modes = 12
width = 32


num_eigenfunc = 5       
H = 32           # hidden layer dimensionality
N_H = 2          # number of hidden layers
lifting_dim = 32 # the latent dimensionality

r1 = 1
r2 = 1
s1 = int(((129 - 1) / r1) + 1)
s2 = int(((129 - 1) / r2) + 1)

grid_range = 1
in_channel = 4   # (a(x,y), x, y, q) for this case

grid_size_x = s1
grid_size_y = s2 
grid_size = grid_size_x, grid_size_y

data_name='pipe'
model_class=MNO_Net_Gramm_2D

loss_type = 'l2'

iterations = epochs*(ntrain//batch_size)

x_test, y_test, train_loader, test_loader, test_loader2 = read_pipe_data(data_path, ntrain, ntest, r1, r2, s1, s2, N, batch_size)
    
# build_and_train_model(
#     data_name=data_name, model_class=model_class, 
#     x_test=x_test, y_test=y_test, train_loader=train_loader, test_loader=test_loader,
#     ntrain=ntrain, ntest=ntest, num_eigenfunc=num_eigenfunc, H=H, N_H=N_H, lifting_dim=lifting_dim, 
#     epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, step_size=step_size,  
#     gamma=gamma, grid_size=grid_size, in_channel=in_channel, grid_range=grid_range, device=device,
#     loss_type=loss_type, random_seed=random_seed
#     )
grid_search_tune_model(
            data_name=data_name,
            model_class=model_class, 
            x_test=x_test, y_test=y_test,
            train_loader=train_loader, test_loader=test_loader, 
            ntrain=ntrain, ntest=ntest,  
            epochs=epochs, batch_size=batch_size, 
            learning_rate=learning_rate, step_size=step_size, 
            gamma=gamma, grid_size=grid_size, 
            in_channel=in_channel, grid_range=grid_range, 
            device=device, loss_type=loss_type, 
            random_seed=random_seed
            )
