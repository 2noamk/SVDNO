"""
Authors:    r.j.j.mackenbach@tue.nl
            r.j.g.v.sloun@tue.nl
            danielfreedman@google.com
This code is meant as an MNO implementation of the 1D Burgers equation.
Here we take the Gram-orthonormalization approach to obtain orthonormal
eigenfunctions.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import matplotlib.pyplot as plt
import operator
from functools import reduce
from functools import partial
from timeit import default_timer
import h5py
import scipy
from utilities3 import *


# Set seed so that we always have same initial condition
torch.manual_seed(0)
np.random.seed(0)



class MNO_1D(nn.Module):
    def __init__(self):
        super(MNO_1D, self).__init__()

        # define the layers of the MLP (FCN)
        self.model = nn.Sequential(
            # First layer
            nn.Linear(in_channel, H),
            nn.Softplus(),
            nn.Linear(H, H),
            nn.Softplus(),
            nn.Linear(H, H),
            nn.Softplus(),
            nn.Linear(H, H),
            nn.Softplus(),
            nn.Linear(H, H),
            nn.Softplus(),
            nn.Linear(H, num_eigenfunc),
            nn.Softplus()
        )

    def forward(self, x):
        # forward pass
        x_out = self.model(x)
        return x_out

class MNO_Net(nn.Module):
    def __init__(self):
        super(MNO_Net, self).__init__()
        """
        The total network. In this implementation we hard-coded
        4 unique Kernel layers, but we can of course generalize
        to any number of Kernel layers.
        """
        # The input lift
        self.lift  = nn.Linear(2, lifting_dim) # input channel is 2: (x, a(x))

        # The Mercer parameterisation per layer
        self.mp0 = Parameter(torch.randn(num_eigenfunc))
        self.mp1 = Parameter(torch.randn(num_eigenfunc))
        self.mp2 = Parameter(torch.randn(num_eigenfunc))
        self.mp3 = Parameter(torch.randn(num_eigenfunc))
        self.mp0.requires_grad = True
        self.mp1.requires_grad = True
        self.mp2.requires_grad = True
        self.mp3.requires_grad = True

        # The linear transformations (why the heck is this a conv!?)
        # (Answer: conv with kernelsize=1 is a matrix mult. We use this
        #  because generalizing to N dimension is then simply convNd)
        # Also, in style of FNO, these are all unique, whereas
        # we only use one set of eigenfunctions
        self.w0 = nn.Conv1d(lifting_dim, lifting_dim, 1)
        self.w1 = nn.Conv1d(lifting_dim, lifting_dim, 1)
        self.w2 = nn.Conv1d(lifting_dim, lifting_dim, 1)
        self.w3 = nn.Conv1d(lifting_dim, lifting_dim, 1)

        # The MNO output
        self.MNO = MNO_1D()

        # No idea why these are here, but the FNO had them too ¯\_(ツ)_/¯
        self.fc1 = nn.Linear(lifting_dim, 2*lifting_dim)
        self.fc2 = nn.Linear(2*lifting_dim, 1)

    def forward(self, x):
        # x = 1, grid_size, 2
        x = x[0,:,:]  # x = grid_size, 2

        # mp0_tens = (self.mp0).unsqueeze(1).unsqueeze(2).repeat(1,
        #                                 #   num_eigenfunc, lifting_dim)
        # mp1_tens = (self.mp1).unsqueeze(1).unsqueeze(2).repeat(1,
        #                                   num_eigenfunc, lifting_dim)
        # mp2_tens = (self.mp2).unsqueeze(1).unsqueeze(2).repeat(1,
        #                                   num_eigenfunc, lifting_dim)
        # mp3_tens = (self.mp3).unsqueeze(1).unsqueeze(2).repeat(1,
        #                                   num_eigenfunc, lifting_dim)
        # mpi_tens = num_eigenfunc, num_eigenfunc, lifting_dim
        mp0_tens = self.mp0.unsqueeze(0).unsqueeze(2).repeat(
            grid_size, 1, lifting_dim)
        mp1_tens = (self.mp1).unsqueeze(0).unsqueeze(2).repeat(
            grid_size, 1, lifting_dim)
        mp2_tens = (self.mp2).unsqueeze(0).unsqueeze(2).repeat(
            grid_size, 1, lifting_dim)
        mp3_tens = (self.mp3).unsqueeze(0).unsqueeze(2).repeat(
            grid_size, 1, lifting_dim)
        
        
        x_dom = x[:,0].flatten() # x_dom = grid_size
        x_len = len(x_dom) # grid_size (int)
        x_dom_tens = x_dom.unsqueeze(1).unsqueeze(2).repeat(1, num_eigenfunc, lifting_dim)
        # x_dom_tens = grid_size, num_eigenfunc, lifting_dim
        x_dom_tens_Gram = x_dom.unsqueeze(1).unsqueeze(2).repeat(1, num_eigenfunc, num_eigenfunc)
        # x_dom_tens_Gram = grid_size, num_eigenfunc, num_eigenfunc

        # Let's calculate the Gram matrix and the orthonomal eigs
        # I use a brute force approach here, which doubly calculates
        # the symmetric components. This can of course be made more efficient
        # by roughly a factor 2, but hey this is clean code :p
        x_gamma = self.MNO(x.float()) # x_gamma = grid_size, num_eigenfunc
        x_gamma_tens = x_gamma.unsqueeze(2).repeat(1, 1, num_eigenfunc) 
        # x_gamma_tens = grid_size, num_eigenfunc, num_eigenfunc
        x_gamma_tens_trans = x_gamma.unsqueeze(1).repeat(1, num_eigenfunc, 1) 
        # x_gamma_tens_trans = grid_size, num_eigenfunc, num_eigenfunc
        G_mat = torch.trapz(
            torch.mul(
                x_gamma_tens, 
                x_gamma_tens_trans
                ),
            x_dom_tens_Gram,
            dim=0) # G_mat = num_eigenfunc, num_eigenfunc
        G_mat = torch.nan_to_num(G_mat, nan=0.0, posinf=1e6, neginf=-1e6)
        # U, S, Vh = torch.linalg.svd(G_mat)

        eig_val, eig_vec = torch.linalg.eigh(G_mat)
        # eig_val = num_eigenfunc, eig_vec = num_eigenfunc, num_eigenfunc


        # Let's calculate A_mat.
        # ADDED ABS HERE DUE TO NAN POPPING UP - NEEDS TO BE RESOLVED
        # print(eig_val.shape)
        sqrt_in_channelv_mat = torch.diag(torch.pow(torch.abs(eig_val), -0.5))
        # sqrt_in_channelv_mat = num_eigenfunc, num_eigenfunc
        # sqrt_in_channelv_mat      = torch.diag(torch.pow(torch.abs(eig_val[:,0]), -0.5),
        #                       diagonal=0)

        U_transpose_mat     = torch.transpose(eig_vec,0,1)
        # U_transpose_mat = num_eigenfunc, num_eigenfunc
        # print(sqrt_in_channelv_mat.dtype)  # Expected: torch.float64
        # print(U_transpose_mat.dtype)  # Expected: torch.complex128
        # sqrt_in_channelv_mat = sqrt_in_channelv_mat.to(torch.complex128)
        U_transpose_mat = U_transpose_mat.real  # Extract the real part

        A_mat = torch.mm(sqrt_in_channelv_mat, U_transpose_mat)
        # A_mat = num_eigenfunc, num_eigenfunc
        # And finally let's let A_mat act on gamma(x)
        # and make a handy-dandy tensor out of them
        x_eigs = torch.einsum('ij, xj -> xi', A_mat.float(), x_gamma.float())
        # x_eigs = grid_size, num_eigenfunc
        x_eigs_tens = x_eigs.unsqueeze(2).repeat(1, 1, lifting_dim)
        # x_eigs_tens = grid_size, num_eigenfunc, lifting_dim
        # Lift input
        x = self.lift(x.float())
        # x = grid_size, lifting_dim

        ########################## KERNEL OPERATION ############################
        # we make the input compatible with the eigenfunc & domain tensor
        x_tens = x.unsqueeze(1).repeat(1, num_eigenfunc, 1)
        # x_tens = grid_size, num_eigenfunc, lifting_dim
        # Hadamard product to find integrand
        integrand_tens  = torch.mul(x_eigs_tens, x_tens)
        # integrand_tens = grid_size, num_eigenfunc, lifting_dim
        # calculate integral and tranform back to full tensor
        x_integral      = torch.trapz(integrand_tens, x_dom_tens, dim=0)
        # x_integral = num_eigenfunc, lifting_dim
        x_integral_tens = x_integral.unsqueeze(0).repeat(x_len,1,1)
        # x_integral_tens = grid_size, num_eigenfunc, lifting_dim
        # Calculate Mercer sum
        x_kernel_param = torch.sum(
            torch.mul(
                torch.mul(x_integral_tens, mp0_tens),
                # x_integral_tens = grid_size, num_eigenfunc, lifting_dim, mp0_tens = num_eigenfunc, num_eigenfunc, lifting_dim
                x_eigs_tens
                # x_eigs_tens = grid_size, num_eigenfunc, lifting_dim
                ),
            dim=1
            ).float()
        # x_kernel_param = grid_size, lifting_dim
        # Calculate linear contribution
        x_lin = self.w0(x.T) # x_lin = grid_size, lifting_dim
        # Sum and activate to find final result
        x = F.softplus(x_kernel_param + x_lin.T)
        ########################################################################



        ########################## KERNEL OPERATION ############################
        # we make the input compatible with the eigenfunc & domain tensor
        x_tens  = x.unsqueeze(1).repeat(1, num_eigenfunc, 1)
        # Hadamard product to find integrand
        integrand_tens  = torch.mul(x_eigs_tens, x_tens)
        # calculate integral and tranform back to full tensor
        x_integral      = torch.trapz(integrand_tens, x_dom_tens, dim=0)
        x_integral_tens = x_integral.unsqueeze(0).repeat(x_len,1,1)
        # Calculate Mercer sum
        x_kernel_param  = torch.sum(torch.mul(torch.mul(x_integral_tens,
                          mp1_tens),x_eigs_tens),dim=1).float()
        # Calculate linear contribution
        x_lin = self.w1(x.T)
        # Sum and activate to find final result
        x = F.softplus(x_kernel_param + x_lin.T)
        ########################################################################




        ########################## KERNEL OPERATION ############################
        # we make the input compatible with the eigenfunc & domain tensor
        x_tens = x.unsqueeze(1).repeat(1, num_eigenfunc, 1)
        # Hadamard product to find integrand
        integrand_tens  = torch.mul(x_eigs_tens, x_tens)
        # calculate integral and tranform back to full tensor
        x_integral      = torch.trapz(integrand_tens, x_dom_tens, dim=0)
        x_integral_tens = x_integral.unsqueeze(0).repeat(x_len,1,1)
        # Calculate Mercer sum
        x_kernel_param  = torch.sum(torch.mul(torch.mul(x_integral_tens,
                          mp2_tens),x_eigs_tens),dim=1).float()
        # Calculate linear contribution
        x_lin           = self.w2(x.T)
        # Sum and activate to find final result
        x = F.softplus(x_kernel_param + x_lin.T)
        ########################################################################



        ########################## KERNEL OPERATION ############################
        # we make the input compatible with the eigenfunc & domain tensor
        x_tens          = x.unsqueeze(1).repeat(1, num_eigenfunc, 1)
        # Hadamard product to find integrand
        integrand_tens  = torch.mul(x_eigs_tens, x_tens)
        # calculate integral and tranform back to full tensor
        x_integral      = torch.trapz(integrand_tens, x_dom_tens, dim=0)
        x_integral_tens = x_integral.unsqueeze(0).repeat(x_len,1,1)
        # Calculate Mercer sum
        x_kernel_param  = torch.sum(torch.mul(torch.mul(x_integral_tens,
                          mp3_tens),x_eigs_tens),dim=1).float()
        # Calculate linear contribution
        x_lin           = self.w3(x.T)
        # Sum and activate to find final result
        x = F.softplus(x_kernel_param + x_lin.T)
        ########################################################################


        # Lift final time and project down to get output
        x = self.fc1(x)
        x = F.softplus(x)
        x = self.fc2(x)
        return x

###################### Wrapper function ########################

class Net1d(nn.Module):
    def __init__(self):
        super(Net1d, self).__init__()
        """
        A wrapper function
        """
        self.MNO_wrap = MNO_Net()

    def forward(self, x):
        x = self.MNO_wrap(x)
        return x.squeeze()

    def count_params(self):
        c = 0
        for p in self.parameters():
            c += reduce(operator.mul, list(p.size()))

        return c

################################################################
#  configurations
################################################################
ntrain = 4000
ntest = 1000

sub = 2**3 # subsampling rate
grid_size = 2**13 // sub # total grid size divided by the subsampling rate
s = grid_size

batch_size = 1
learning_rate = 0.001

epochs = 1
step_size = 100
gamma = 0.5


# Here we define the MNO. Let us set the architecture parameters of the MNO:
# in_channel is input dimension (x,a(x))
# H is hidden layer dimensionality
# N_H is the number of hidden layers
# num_eigenfunc is output dimension {gamma(x)} (i.e. the number of eigenfunctions)
in_channel, H, N_H, num_eigenfunc = 2, 100, 5, 10
lifting_dim = 64

################################################################
# extract data
################################################################
# read matlab data
# f = h5py.File('burgers.mat')
f = h5py.File('/home/noam.koren/multiTS/PDE/neural_operator/MNO/MNO_1D.py')
# f = scipy.io.loadmat('/home/noam.koren/multiTS/PDE/data/burgers_data_R10.mat')


# all domain data
domain      = f['domain'][:,0]
# input data [domain_idx,run_idx]
input       = f['input'][:,:]
# output data [domain_idx,t_idx,run_idx]
output      = f['output'][:,-1,:]

# make domain and initial condition into single array
domain_tens = ((domain.reshape(grid_size,1)).repeat(5000,1)).reshape(grid_size,5000,1)
input_tens  = input.reshape(grid_size,5000,1)
# x_input has shape [domain_idx,run_idx,[x,a(x)]]
x_input     = torch.cat((torch.from_numpy(domain_tens), torch.from_numpy(input_tens)), 2)
#permute to make it work
x_input     = x_input.permute(1,0,2)
y_output    = torch.from_numpy(output).permute(1,0)
# Split up data in test and train
x_train     = x_input[:+4000,:,:]
x_test      = x_input[:-1000,:,:]
y_train     = y_output[:+4000,:]
y_test      = y_output[:-1000,:]

# Import data
train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)


# Prepare model
model = Net1d()
print(model.count_params())


################################################################
# training and evaluation
################################################################
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

myloss = LpLoss(size_average=False)
for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_mse = 0
    train_l2 = 0
    for x, y in train_loader:
        optimizer.zero_grad()
        out = model(x)
        # print(out.shape, y.shape)
        # torch.Size([1024]) torch.Size([1, 1024])
        mse = F.mse_loss(out, y, reduction='mean')
        # mse.backward()
        l2 = myloss(out.view(batch_size, -1), y.view(batch_size, -1))
        l2.backward() # use the l2 relative loss

        optimizer.step()
        train_mse += mse.item()
        train_l2 += l2.item()

    scheduler.step()
    model.eval()
    test_l2 = 0.0
    with torch.no_grad():
        for x, y in test_loader:

            out = model(x)
            test_l2 += myloss(out.view(batch_size, -1), y.view(batch_size, -1)).item()

    train_mse /= len(train_loader)
    train_l2 /= ntrain
    test_l2 /= ntest

    t2 = default_timer()
    print(ep, t2-t1, train_mse, train_l2, test_l2)

# torch.save(model, 'model/ns_fourier_burgers_8192')
pred = torch.zeros(y_test.shape)
index = 0
test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=1, shuffle=False)
with torch.no_grad():
    for x, y in test_loader:
        test_l2 = 0

        out = model(x)
        pred[index] = out

        test_l2 += myloss(out.view(1, -1), y.view(1, -1)).item()
        print(index, test_l2)
        index = index + 1

scipy.io.savemat('pred/burger_test.mat', mdict={'pred': pred.cpu().numpy()})
