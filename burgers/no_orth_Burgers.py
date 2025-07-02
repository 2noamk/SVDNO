import numpy as np
import torch
import sys
sys.path.append('/u/noamkoren/SVDNO/')
from train_model import build_and_train_model
from read_data import read_burgers_data
from MNO.mno1d import MNO1d
from burgers.svd1d_Burgers import data_name, data_path, ntrain, ntest, batch_size, learning_rate, epochs, step_size, gamma
from burgers.svd1d_Burgers import num_eigenfunc, H, N_H, lifting_dim, sub, grid_size, grid_range, in_channel, loss_type

random_seed = 0
torch.manual_seed(random_seed)
np.random.seed(random_seed)

import random
random.seed(random_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(random_seed)
device = ('cuda' if torch.cuda.is_available() else 'cpu')

model_class = MNO1d

if __name__ == "__main__":
    x_test, y_test, train_loader, test_loader = read_burgers_data(data_path, ntrain, ntest, sub, batch_size)

    no_orth=True

    build_and_train_model(
        data_name=data_name, model_class=model_class, 
        x_test=x_test, y_test=y_test, train_loader=train_loader, test_loader=test_loader,
        ntrain=ntrain, ntest=ntest, num_eigenfunc=num_eigenfunc, H=H, N_H=N_H, lifting_dim=lifting_dim, 
        epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, step_size=step_size,  
        gamma=gamma, grid_size=grid_size, in_channel=in_channel, grid_range=grid_range, device=device,
        loss_type=loss_type, random_seed=random_seed, mno=False, no_orth=no_orth
        )

    """
    bsub -q normal -gpu num=1:mode=exclusive_process -M 80G -n 32  -o /u/noamkoren/SVDNO/ablations/no_orth_burgers.txt python -u /u/noamkoren/SVDNO/burgers/no_orth_Burgers.py
    """
