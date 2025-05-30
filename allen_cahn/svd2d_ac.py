import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.nn.parameter import Parameter
from timeit import default_timer

import sys
sys.path.append('/home/noam.koren/multiTS/PDE/neural_operator/svd_op/')
from utils import *
from train_model import grid_search_tune_model, build_and_train_model
from read_data import read_AC_data
from svd2d import MNO_Net_Gramm_2D

random_seed = 0
torch.manual_seed(random_seed)
np.random.seed(random_seed)
import random
random.seed(random_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(random_seed)
device = ('cuda' if torch.cuda.is_available() else 'cpu')


""" Model configurations """
data_path = '/home/noam.koren/multiTS/PDE/data/ac/Allen_cahn_2d_128_128_T10.mat'
ntrain = 1400
ntest = 100

batch_size = 20
learning_rate = 0.001

epochs = 1
step_size = 25   # weight-decay step size
gamma = 0.75      # weight-decay rate

num_eigenfunc = 5       
H = 32           # hidden layer dimensionality
N_H = 2          # number of hidden layers
lifting_dim = 32 # the latent dimensionality

grid_range = 1
in_channel = 3   # (a(x,y), x, y) for this case

r = 3
s = int(((129 - 1)/r) + 1)
grid_size_x = s
grid_size_y = s

grid_size = grid_size_x, grid_size_y

data_name='allen_cahn'
model_class=MNO_Net_Gramm_2D

loss_type = 'l2'
iterations = epochs*(ntrain//batch_size)

x_test, y_test, train_loader, test_loader, y_normalizer = read_AC_data(
    data_path, ntrain, ntest, r, s, batch_size)

grid_search_tune_model(
            data_name=data_name,
            model_class=model_class, 
            x_test=x_test, y_test=y_test, train_loader=train_loader, test_loader=test_loader, 
            ntrain=ntrain, ntest=ntest,  
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, step_size=step_size, 
            gamma=gamma, grid_size=grid_size, in_channel=in_channel, grid_range=grid_range, device=device,
            loss_type=loss_type, random_seed=random_seed)