import numpy as np
import torch
import sys
sys.path.append('/home/noam.koren/multiTS/PDE/neural_operator/svd_op/')
from train_model import grid_search_tune_model, build_and_train_model
from read_data import read_burgers_data
from svd1d import MNO_Net_Gramm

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
data_path = '/home/noam.koren/multiTS/PDE/data/burgers/burgers_data_R10.mat'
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

sub = 2**3       # subsampling rate
grid_size = 2**13 // sub # total grid size divided by the subsampling rate
grid_range = 1
in_channel = 2   # (a(x), x) for this case

model_class = MNO_Net_Gramm

loss_type = 'l2'
iterations = epochs*(ntrain//batch_size)

x_test, y_test, train_loader, test_loader = read_burgers_data(data_path, ntrain, ntest, sub, batch_size)

build_and_train_model(
    data_name=data_name, model_class=model_class, 
    x_test=x_test, y_test=y_test, train_loader=train_loader, test_loader=test_loader,
    ntrain=ntrain, ntest=ntest, num_eigenfunc=num_eigenfunc, H=H, N_H=N_H, lifting_dim=lifting_dim, 
    epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, step_size=step_size,  
    gamma=gamma, grid_size=grid_size, in_channel=in_channel, grid_range=grid_range, device=device,
    loss_type=loss_type, random_seed=random_seed
    )


# grid_search_tune_model(
#             data_name=data_name,
#             model_class=MNO_Net_Gramm, 
#             x_test=x_test, y_test=y_test, train_loader=train_loader, test_loader=test_loader, 
#             ntrain=ntrain, ntest=ntest,  
#             epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, step_size=step_size, 
#             gamma=gamma, grid_size=grid_size, in_channel=in_channel, grid_range=grid_range, device=device,
#             loss_type=loss_type, random_seed=random_seed)