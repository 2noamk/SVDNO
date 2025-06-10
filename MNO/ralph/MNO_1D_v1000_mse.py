"""
Authors:    r.j.j.mackenbach@tue.nl
            r.j.g.v.sloun@tue.nl
            danielfreedman@google.com


This code is meant as an MNO implementation of the 1D Burgers equation.
"""


import  os
from    torch.nn.parameter  import  Parameter
from    functools           import  reduce
from    functools           import  partial
from    timeit              import  default_timer
import  numpy               as      np
import  torch.nn            as      nn
import  torch.nn.functional as      F
import  matplotlib.pyplot   as      plt
import  h5py
import  scipy
import  time
import  operator
import  torch
from    jupyterplot         import  ProgressPlot
import sys


from neural_operator.svd_op.results.utils import LpLoss


args = sys.argv  # a list of the arguments provided (str)
print("running MNO", args)
# argv1, argv2, argv3, argv4, argv5 = int(args[1]), int(args[2]), int(args[3]), int(args[4]), int(args[5])

torch.cuda.set_device(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# generate axes object for plotting in later
ax = plt.gca()
############################################


# print the number of parameters
def count_params(model):
    c = 0
    for p in list(model.parameters()):
        c += reduce(operator.mul, list(p.size()))
    return c

# # training the model
# def train_model_gramm(model_NN, optimizer, scheduler, num_epochs):

#     # Set model to train
#     model_NN.train()

#     mse_plt = []
#     orn_plt = []

#     pp = ProgressPlot(line_names=["log(MSE cost)", "log(Orthonormality)"])

#     # iterate over epochs
#     for epoch in range(num_epochs):

#         print('Epoch {}/{}'.format(epoch, num_epochs - 1))
#         print('-' * 20)

#         for x, y in train_loader:
#             x, y = x.to(device), y.to(device)
#             optimizer.zero_grad()
#             out, gramm = model_NN(x)
#             gramm = gramm.to(device)
#             MSE = torch.square(out.flatten() - y.flatten())
#             uni = torch.eye(gramm.size()[0]).to(device)
#             ORN = (gramm - uni)
#             mse_s = torch.mean(MSE)
#             orn_s = torch.mean((ORN.flatten())**2)
#             mse_orn = mse_s + orn_s

#             mse_orn.backward()
#             optimizer.step()

#             pp.update([[np.log(mse_s.cpu().detach().numpy()), np.log(orn_s.cpu().detach().numpy())]])

#             mse_plt.append(mse_s.cpu().detach().numpy())
#             orn_plt.append(orn_s.cpu().detach().numpy())

#         scheduler.step()

#     return mse_plt, orn_plt


# # training the model
# def test_model_gramm(model_NN):
#     with torch.no_grad():
#         mse_arr = np.asarray([])
#         orn_arr = np.asarray([])
#         for x, y in test_loader:
#             x, y = x.to(device), y.to(device)

#             out, gramm = model_NN(x)
#             gramm = gramm.to(device)
#             ABS = torch.abs(out.flatten() - y.flatten())
#             uni = torch.eye(gramm.size()[0]).to(device)
#             ORN = (gramm - uni)
#             mse_s = torch.mean(ABS)
#             orn_s = torch.mean(torch.abs(ORN.flatten()))
#             mse_arr = np.append(mse_arr,mse_s.cpu().detach().numpy())
#             orn_arr = np.append(orn_arr,orn_s.cpu().detach().numpy())

#     return mse_arr, orn_arr

################################################################
##################### GENERAL REMARKS ##########################
################################################################
# It is convenient to make some conventions concerning indexing
# We choose the following indexing conventions:
# v_t[latent_dimension_idx, domain_idx]
# gamma[function_idx,       domain_idx]
# phi[eigenfunction_idx,    domain_idx]
# domain[domain_idx]
# mp[eigenfunction_idx,latent_dimension_idx,latent_dimension_idx]
# z[domain_idx, (x,a(x))]
################################################################
##################### GENERAL REMARKS ##########################
################################################################


################################################################
###################### MNO components ##########################
################################################################

# The MLP class, returns the eigenfunctions
class MLP(nn.Module):
    def __init__(self, D_in, D_out, H, N_H):
        """
        The MLP generating the eigenfunctions. Has several hyperparameters:
        D_in    - input dimensionality
        D_out   - output dimensionality (i.e. number of eigenfunctions)
        H       - hidden layer dimensionality
        N_H     - number of hidden layers
        """
        super(MLP, self).__init__()

        # input layer
        self.in_layer = nn.Linear(D_in,H)

        # hidden layer
        self.hidden = nn.ModuleList()
        for k in range(N_H):
            self.hidden.append(nn.Linear(H, H))

        # Output layer
        self.out_layer = nn.Linear(H, D_out)

        # the gaussian parameters:
        # offset (average)
        self.mu     = torch.nn.Parameter(torch.tensor(0.))
        self.mu.requires_grad   = True
        # Standard deviation
        self.sigma  = torch.nn.Parameter(torch.tensor(1.))
        self.sigma.requires_grad= True

    def forward(self, x):
        "Feedforward, nonlinearity is sinusoid"
        # input layer + nonlinearity
        ax    = x[...,1]
        # print(x)
        x     = self.in_layer(x)
        # hidden layers + nonlinearity
        for layer in self.hidden:
            x = torch.sin(2 * np.pi * layer(x))
        # output layer
        output_linear   = self.out_layer(x)
        # We tack on a Gaussian in the a(x) direction to ensure
        # that the integral over the domain converges
        ax_tens = torch.einsum('...j,...ji->...ji',ax,torch.ones_like(output_linear))
        output  = output_linear * torch.exp( - torch.square( (ax_tens-self.mu)/self.sigma ) )

        return output, torch.abs(self.sigma), self.mu

# The kernel operator class, maps v_{t} to v_{t+1}.
class kernel_operator(nn.Module):
    def __init__(self, D_lift, D_out):
        """
        The kernel operator. Maps v_{t} to v_{t+1}.
        Has hyperparameters
        D_lift  - the latent dimensionality
        D_out   - the number of eigenfunctions
        """
        super(kernel_operator, self).__init__()

        # linear transform
        self.w_lin              = nn.Linear(D_lift, D_lift)

        # kernel parameterisation
        self.mp                 = Parameter(torch.randn(D_out,D_lift,D_lift))
        self.mp.requires_grad   = True

    def forward(self, v_t, phi, domain):
        "Feedforward, nonlinearity is ReLU"
        ## First calculate inner product of v_t and phi
        # construct integrand-tensor
        # print(v_t.size(), phi.size(),domain.size())
        integrand           = torch.einsum('nij,nkj->nikj', v_t, phi)
        # construct domain-of-integration tensor
        integration_domain  = torch.einsum('nj,nikj->nikj', domain, torch.ones_like(integrand))
        # integral[latent_dimension_idx, eigenfunction_idx]
        integral            = torch.trapz(integrand, integration_domain, dim=3)

        ## Now calculate the kernel via mercer
        #  transform with mercer parameters
        mercer_kernel   = torch.einsum('lij,nlx,njl->nix', self.mp, phi, integral)

        # Do final non-linearity to find full kernel operation
        output = F.relu( (self.w_lin(v_t.permute(0,2,1))).permute(0,2,1)  + mercer_kernel)

        return output

class gramm_matrix(nn.Module):
    def __init__(self,D_in, D_out, H, N_H):
        """
        Returns the Gramm matrix
        """
        super(gramm_matrix, self).__init__()

        self.MNO_MLP = MLP(D_in, D_out, H, N_H)

    def forward(self, x_res, ax_res, n_sigma, sigma, mu):
        "Feed-forward. No non-linearities or learning parameters here"
        # construct domain
        x_dom   = torch.linspace(0, 1, steps=x_res).to(device)
        ax_dom  = torch.linspace(mu - n_sigma*sigma, mu + n_sigma*sigma, steps=n_sigma*ax_res).to(device)
        grid_x, grid_ax = torch.meshgrid(x_dom, ax_dom, indexing='ij')
        grid_full       = torch.stack((grid_x, grid_ax), dim=-1)
        # construct eigenfunctions
        eigs, _, _      = self.MNO_MLP(grid_full)
        eigs_product    = torch.einsum('xal,xam->xalm', eigs, eigs)
        # construct domain
        ax_int          = torch.einsum('a,xalm->xalm', ax_dom, torch.ones_like(eigs_product))
        # calculate the first integral
        integral_ax     = torch.trapz(eigs_product, ax_int, dim=1)
        # second integral
        x_int           = torch.einsum('x,xlm->xlm', x_dom, torch.ones_like(integral_ax))
        # calculate second integral
        gramm_matrix    = torch.trapz(integral_ax, x_int, dim=0)

        # cont_plot = ax.contourf(grid_x.detach().numpy(), grid_ax.detach().numpy()/sigma - mu/sigma, eigs[...,0].detach().numpy(),)
        # plt.xlim(0, 1)
        # plt.ylim(-n_sigma, n_sigma)
        # cb = plt.colorbar(cont_plot)
        # plt.draw()
        # plt.pause(0.01) #is necessary for the plot to update for some reason
        # for coll in cont_plot.collections:
        #     coll.remove()
        # cb.remove()

        return gramm_matrix

################################################################
####################### The full model #########################
################################################################

class MNO_Net_Gramm(nn.Module):
    def __init__(self, D_in, D_out, H, N_H, D_lift):
        super(MNO_Net_Gramm, self).__init__()
        """
        The total network. We've hardcoded 4 kernel layers here
        """
        # The MLP
        self.MNO_MLP = MLP(D_in, D_out, H, N_H)

        # The kernel operator
        self.MNO_KO  = kernel_operator(D_lift, D_out)

        # The gramm matrix generator
        self.MNO_GRM = gramm_matrix(D_in, D_out, H, N_H)

        # The input lift
        self.lift  = nn.Linear(2, D_lift) # input channel is 2: (x, a(x))

        # The output projection
        self.fc1 = nn.Linear(D_lift, 2*D_lift)
        self.fc2 = nn.Linear(2*D_lift, 1)

    def forward(self, z, x_res=100, ax_res=100, n_sigma=2):

        # lift input to construct v
        v       = torch.einsum('...ij->...ji', self.lift(z) )
        domain  = z[...,0]
        # constructing the eigenfunctions
        gamma_t, sigma, mu  = (self.MNO_MLP(z))
        gamma   = torch.einsum('...ij->...ji', gamma_t)
        # construct the gramm matrix
        gramm   = self.MNO_GRM(x_res, ax_res, n_sigma, sigma.item(), mu.item())


        # do 4 kernel operations
        v = self.MNO_KO(v, gamma, domain)
        v = self.MNO_KO(v, gamma, domain)
        v = self.MNO_KO(v, gamma, domain)
        v = self.MNO_KO(v, gamma, domain)

        # permute for final projections
        v = v.permute(0,2,1)
        # final projecting function
        v = self.fc1(v)
        v = F.softplus(v)
        output = self.fc2(v)

        return output, gramm

################################################################
# Build model
################################################################

# Set seed so that we always have same initial condition
torch.manual_seed(0)
np.random.seed(0)

# Make model

        
D_in = 2#argv1#2
D_out = 4 #argv2#4
H = 32#argv3#32
N_H = 3#argv4#3
D_lift = 32#argv5#32
model = MNO_Net_Gramm(D_in=D_in, D_out=D_out, H=H, N_H=N_H, D_lift=D_lift).to(device)
# print(count_params(model))

################################################################
#  configurations
################################################################
ntrain  = 1000
ntest   = 100
n_batch = 20 # batchsize

################################################################
# extract data
################################################################
# read matlab data
f = h5py.File('/home/noam.koren/multiTS/PDE/data/burgers_v1000_t200_r1024_N2048.mat')

# all domain data
# domain      = (f['domain'][:,0])
domain = f['x'][:1024, 0]  # shape (1024,)
# input data [domain_idx,run_idx]
input       = (f['input'][:,:])
# output data [domain_idx,t_idx,run_idx]
output      = (f['output'][:,-1,:])

# make domain and initial condition into single array
domain_tens = ((domain.reshape(1024,1)).repeat(2048,1)).reshape(1024,2048,1)
input_tens  = input.reshape(1024,2048,1)
# x_input has shape [domain_idx,run_idx,[x,a(x)]]
x_input     = torch.cat((torch.from_numpy(domain_tens), torch.from_numpy(input_tens)), 2)
#permute to make it work
x_input     = (x_input.permute(1,0,2)).float()
y_output    = (torch.from_numpy(output).permute(1,0)).float()
# Split up data in test and train
x_train     = x_input[:+ntrain,:,:]
x_test      = x_input[-ntest:,:,:]
y_train     = y_output[:+ntrain,:]
y_test      = y_output[-ntest:,:]

# Import data
train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train), shuffle=True,  batch_size=n_batch)
test_loader  = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test,  y_test),  shuffle=False, batch_size=n_batch)

################################################################
# training and evaluation
################################################################
batch_size = n_batch
learning_rate = 0.001

epochs = 500
step_size = 100
gamma = 0.5

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma,verbose=False)

# Set model to train
model.train()

mse_trn = []
orn_trn = []

# pp = ProgressPlot(line_names=["log(MSE cost)", "log(Orthonormality)"]) #!!!
# iterate over epochs
for epoch in range(epochs):

    print('Epoch {}/{}'.format(epoch, epochs - 1))
    print('-' * 20)
    epoch_mse = []
    epoch_orn = []

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out, gramm = model(x)
        gramm = gramm.to(device)
        MSE = torch.square(out.flatten() - y.flatten())
        uni = torch.eye(gramm.size()[0]).to(device)
        ORN = (gramm - uni)
        mse_s = torch.mean(MSE)
        orn_s = torch.mean((ORN.flatten())**2)
        mse_orn = mse_s + orn_s

        mse_orn.backward()
        optimizer.step()

        # pp.update([[np.log(mse_s.cpu().detach().numpy()), np.log(orn_s.cpu().detach().numpy())]]) #!!!

        mse_trn.append(mse_s.cpu().detach().numpy())
        orn_trn.append(orn_s.cpu().detach().numpy())
        epoch_mse.append(mse_s.cpu().detach().numpy())
        epoch_orn.append(orn_s.cpu().detach().numpy())

    scheduler.step()
    print(f"Train MSE Loss: {np.mean(epoch_mse):.6f}, ORN Loss: {np.mean(epoch_orn):.6f}")



myloss = LpLoss(size_average=False)
# batch_size=1
# test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=1, shuffle=False)

# # set model to evaluation
# model.eval()
# # test the model
# with torch.no_grad():
#         l2_tst = np.asarray([])
#         mse_tst = np.asarray([])
#         mae_tst = np.asarray([])
#         orn_mse_tst = np.asarray([])
#         orn_mae_tst = np.asarray([])
#         for x, y in test_loader:
#             x, y = x.to(device), y.to(device)

#             out, gramm = model(x)
#             gramm = gramm.to(device)
            
#             test_l2 = myloss(out.view(batch_size, -1), y.view(batch_size, -1)).item()
            
#             mse_s = torch.mean(torch.square(out.flatten() - y.flatten()))
#             mae_s = torch.mean(torch.abs(out.flatten() - y.flatten()))

#             uni = torch.eye(gramm.size()[0]).to(device)
#             ORN = (gramm - uni)
            
#             orn_mae = torch.mean(torch.abs(ORN.flatten()))
#             orn_mse = torch.mean((ORN.flatten())**2)
            
#             l2_tst = np.append(l2_tst, test_l2)
#             mse_tst = np.append(mse_tst, mse_s.cpu().detach().numpy())
#             mae_tst = np.append(mae_tst, mae_s.cpu().detach().numpy())
#             orn_mse_tst = np.append(orn_mse_tst, orn_mse.cpu().detach().numpy())
#             orn_mae_tst = np.append(orn_mae_tst, orn_mae.cpu().detach().numpy())
            

# print(f"Test L2 Loss: {np.mean(l2_tst):.6f}")
# print(f"Test MSE Loss: {np.mean(mse_tst):.6f}, ORN Loss: {np.mean(orn_mse_tst):.6f}")
# print(f"Test MAE Loss: {np.mean(mae_tst):.6f}, ORN Loss: {np.mean(orn_mae_tst):.6f}")


""" Prediction """
pred = []
test_e = []
test_orn = []
batch_size = 1
test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=1, shuffle=False)
with torch.no_grad():
    
    index = 0
    for x, y in test_loader:
        test_l2 = 0 
        x, y = x.to(device), y.to(device)

        out, gramm = model(x)
        test_l2 = myloss(out.view(batch_size, -1), y.view(batch_size, -1)).item()

        gramm = gramm.to(device)
        uni = torch.eye(gramm.size()[0]).to(device)
        test_orn.append(torch.mean(((gramm - uni).flatten())**2))

        test_e.append(test_l2)
        pred.append(out)
        print("Batch-{}, Test-loss-{:0.6f}, Test-orn-{:0.6f}".format(index, test_l2, test_orn[-1]))
        index += 1

pred = torch.cat((pred))
test_e = torch.tensor((test_e)) 
test_orn = torch.tensor((test_orn))  
print('Mean Error:', 100*torch.mean(test_e).numpy())
print('Orn Error:', torch.mean(test_orn).numpy())

# Path
dir_name  = 'model_MNO_Din={}_Dout={}_H={}_NH={}_Dlift={}'.format(D_in,D_out,H,N_H,D_lift)
p = '/home/noam.koren/multiTS/PDE/neural_operator/Mercer-Neural-Operator-master/models'
path = os.path.join(p, dir_name)
os.mkdir(path)
torch.save(model, '/home/jupyter/Mercer-Neural-Operator/models/model_MNO_Din={}_Dout={}_H={}_NH={}_Dlift={}/model'.format(D_in,D_out,H,N_H,D_lift))
np.save(p + '/model_MNO_Din={}_Dout={}_H={}_NH={}_Dlift={}/mse_trn.npy'.format(D_in,D_out,H,N_H,D_lift), mse_trn)
np.save(p + '/model_MNO_Din={}_Dout={}_H={}_NH={}_Dlift={}/orn_trn.npy'.format(D_in,D_out,H,N_H,D_lift), orn_trn)
np.save(p + '/model_MNO_Din={}_Dout={}_H={}_NH={}_Dlift={}/mse_tst.npy'.format(D_in,D_out,H,N_H,D_lift), mse_tst)
np.save(p + '/model_MNO_Din={}_Dout={}_H={}_NH={}_Dlift={}/orn_tst.npy'.format(D_in,D_out,H,N_H,D_lift), orn_tst)