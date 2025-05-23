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
import sys
import wandb
import pickle



configs = {
  "learning_rate": 0.1,     # learning rate
  "epochs": 700,            # number of epochs
  "batch_size": 8,          # the batch size
  "step_size": 100,         # learning_rate = learning_rate*gamma every step_size number of epochs
  "gamma": 0.5,             # factor by which learning rate changes
  "weight_decay": 1e-4,     # L2 penalty
  "arch_D_in": 4,           # Number of input dimensions to MLP
  "arch_D_out": 8,          # Number of eigenfunctions (output of MLP)
  "arch_N_H": 3,            # Number of hidden layers in MLP
  "arch_H": 16,             # Hidden layer dimensionality of MLP
  "arch_D_lift": 8,         # Lifted input space for v
  "T": 40,                  # Number of timesteps to predict
  "mu": 0.0,                # average value for gaussian tacked onto MLP
  "sigma": 10.0,            # standard devation for gaussian tacked onto MLP
  "sub": 1                  # subsampling (2 = half resolution per space axis)
}


# Init wandb
wandb.init(project="ReScale_run", entity="mercerneuraloperator", config=configs)







# torch.cuda.set_device(0)
# torch.autograd.set_detect_anomaly(True)
device_val = 'cuda' if torch.cuda.is_available() else 'cpu'
device = torch.device(device_val)


print("running MNO on: " + device_val)


# generate axes object for plotting in later
ax = plt.gca()
############################################




# print the number of parameters
def count_params(model):
    c = 0
    for p in list(model.parameters()):
        c += reduce(operator.mul, list(p.size()))
    return c




# Read matlab data
class MatReader(object):
    def __init__(self, file_path, to_torch=True, to_cuda=False, to_float=True):
        super(MatReader, self).__init__()

        self.to_torch = to_torch
        self.to_cuda = to_cuda
        self.to_float = to_float

        self.file_path = file_path

        self.data = None
        self.old_mat = None
        self._load_file()

    def _load_file(self):
        try:
            self.data = scipy.io.loadmat(self.file_path)
            self.old_mat = True
        except:
            self.data = h5py.File(self.file_path)
            self.old_mat = False

    def load_file(self, file_path):
        self.file_path = file_path
        self._load_file()

    def read_field(self, field):
        x = self.data[field]

        if not self.old_mat:
            x = x[()]
            x = np.transpose(x, axes=range(len(x.shape) - 1, -1, -1))

        if self.to_float:
            x = x.astype(np.float32)

        if self.to_torch:
            x = torch.from_numpy(x)

            if self.to_cuda:
                x = x.cuda()

        return x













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
        # self.mu.requires_grad   = True
        # Standard deviation
        self.sigma  = torch.nn.Parameter(torch.tensor(1.))
        # self.sigma.requires_grad= True





    def forward(self, x , mu, sigma):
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
        output  = output_linear * torch.exp( - torch.square( (ax_tens- mu)/sigma ) )
        del ax, output_linear, ax_tens, x

        return output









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
        ## First calculate q vector
        # construct integrand
        q_integrand         = torch.einsum('nlxyt,njxyt->nljxyt', phi, v_t)
        # do x integral
        x_dom               = domain[:,0,0,0]
        x_integrand         = torch.einsum('x,nljxyt->nljxyt', x_dom, torch.ones_like(q_integrand))
        integral_x          = torch.trapz(q_integrand, x_integrand,     dim=3)
        # do y integral
        y_dom               = domain[0,:,0,1]
        y_integrand         = torch.einsum('y,nljyt->nljyt', y_dom, torch.ones_like(integral_x))
        integral_xy         = torch.trapz(integral_x, y_integrand,      dim=3)
        # do t integral
        t_dom               = domain[0,0,:,2]
        t_integrand         = torch.einsum('t,nljt->nljt', t_dom, torch.ones_like(integral_xy))
        q                   = torch.trapz(integral_xy, t_integrand,     dim=3)

        ## Now calculate the kernel via mercer
        #  transform with mercer parameters
        mercer_kernel   = torch.einsum('nlxyt,lij,nlj->nixyt', phi, self.mp, q)

        # Do final non-linearity to find full kernel operation
        output = F.relu( self.w_lin(v_t.permute(0,4,2,3,1)).permute(0,4,2,3,1)   + mercer_kernel )
        del q_integrand, x_dom, x_integrand, integral_x, y_dom, y_integrand, integral_xy, t_dom, t_integrand, q, mercer_kernel

        return output
















class gramm_matrix(nn.Module):
    def __init__(self,D_in, D_out, H, N_H):
        """
        Returns the Gramm matrix
        """
        super(gramm_matrix, self).__init__()

        self.MNO_MLP = MLP(D_in, D_out, H, N_H)





    def forward(self, mesh_res, ax_res, n_sigma, mu, sigma):
        "Feed-forward. No non-linearities or learning parameters here"
        # construct domain
        x_dom   = torch.linspace(0, 1, steps=mesh_res).to(device)
        y_dom   = torch.linspace(0, 1, steps=mesh_res).to(device)
        t_dom   = torch.linspace(0, 1, steps=mesh_res).to(device)
        ax_dom  = torch.linspace(mu - n_sigma*sigma, mu + n_sigma*sigma, steps=n_sigma*ax_res).to(device)
        grid_x, grid_y, grid_t, grid_ax = torch.meshgrid(x_dom, y_dom, t_dom, ax_dom)
        grid_full       = torch.stack((grid_x, grid_y, grid_t, grid_ax), dim=-1)
        # construct eigenfunctions
        eigs        = self.MNO_MLP(grid_full, mu, sigma)
        eigs_product    = torch.einsum('xytal,xytam->xytalm', eigs, eigs)
        # construct domain and do first integral over x
        x_int          = torch.einsum('x,xytalm->xytalm', x_dom, torch.ones_like(eigs_product))
        integral_x     = torch.trapz(eigs_product, x_int, dim=0)
        # second integral over y
        y_int          = torch.einsum('y,ytalm->ytalm', y_dom, torch.ones_like(integral_x))
        integral_xy    = torch.trapz(integral_x, y_int, dim=0)
        # third integral over t
        t_int          = torch.einsum('t,talm->talm', t_dom, torch.ones_like(integral_xy))
        integral_xyt   = torch.trapz(integral_xy, t_int, dim=0)
        # calculate final integral over a(x)
        a_int          = torch.einsum('a,alm->alm', ax_dom, torch.ones_like(integral_xyt))
        gramm_matrix   = torch.trapz(integral_xyt, a_int, dim=0)


        return gramm_matrix
















################################################################
####################### The full model #########################
################################################################



class MNO_Net_Gramm(nn.Module):
    def __init__(self, D_in, D_out, H, N_H, D_lift,T,mu,sigma):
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
        self.lift  = nn.Linear(4, D_lift) # input channel is 4: (x,y,t,a)

        # reshape time dimension for output space
        self.fct = nn.Linear(10,T)
        # The output projection
        self.fc1 = nn.Linear(D_lift, 2*D_lift)
        self.fc1 = nn.Linear(D_lift, 2*D_lift)
        self.fc2 = nn.Linear(2*D_lift, 1)

        # assign values of sigma and mu to self
        self.mu = mu
        self.sigma = sigma




    def forward(self, ax, domain, mesh_res=20, ax_res=20, n_sigma=2):


        sizes = ax.size()
        n_batch = sizes[0]
        # make domains of right shape
        domain_x = (domain[:,:,:,0].unsqueeze(0)).repeat(n_batch,1,1,1)
        domain_y = (domain[:,:,:,1].unsqueeze(0)).repeat(n_batch,1,1,1)
        domain_t = (domain[:,:,:,2].unsqueeze(0)).repeat(n_batch,1,1,1)

        # reshape for lift
        stack = torch.stack((domain_x, domain_y, domain_t, ax), dim=-1)
        del domain_x, domain_y, domain_t, ax

        # lift input, local in (x,y,t,a) space
        v         = self.lift(stack)
        # permute so that (n_batch,j,x,y,t)
        v         = v.permute(0,4,1,2,3)

        # constructing the eigenfunctions
        gamma = (self.MNO_MLP(stack, self.mu, self.sigma) )
        # print(sigma, mu)
        del stack
        # permute so that (n_batch,l,x,y,t)
        gamma = gamma.permute(0,4,1,2,3)
        # construct the gramm matrix
        gramm   = self.MNO_GRM(mesh_res, ax_res, n_sigma, self.mu, self.sigma)


        # do 4 kernel operations
        v = self.MNO_KO(v, gamma, domain)
        v = self.MNO_KO(v, gamma, domain)
        v = self.MNO_KO(v, gamma, domain)
        v = self.MNO_KO(v, gamma, domain)

        # reshape time axis to solution space
        v = self.fct(v)

        # final projecting function
        v = v.permute(0,2,3,4,1)
        v = self.fc1(v)
        v = F.softplus(v)
        v = self.fc2(v).squeeze()

        return v, gramm











































################################################################
#  configurations
################################################################
ntrain  = 1000
ntest   = 200
T_in = 10
sub = wandb.config.get("sub")
n_batch = wandb.config.get("batch_size") # batchsize



TRAIN_PATH = 'data/ns_V1e-3_N5000_T50.mat'
TEST_PATH =  'data/ns_V1e-3_N5000_T50.mat'








################################################################
# Build model
################################################################

# Set seed so that we always have same initial condition
torch.manual_seed(0)
np.random.seed(0)



# Make model
D_in = wandb.config.get("arch_D_in")
D_out = wandb.config.get("arch_D_out")
H = wandb.config.get("arch_H")
N_H = wandb.config.get("arch_N_H")
D_lift = wandb.config.get("arch_D_lift")
T = wandb.config.get("T")
mu = wandb.config.get("mu")
sigma = wandb.config.get("sigma")

model = MNO_Net_Gramm(D_in=D_in, D_out=D_out, H=H, N_H=N_H, D_lift=D_lift, T=T, mu = mu, sigma = sigma)
wandb.watch(model)



model = nn.DataParallel(model, device_ids=list(range(torch.cuda.device_count())))
model.to(device)















################################################################
# extract data
################################################################
# read data

print('loading data...')

reader = MatReader(TRAIN_PATH)
train_a = reader.read_field('u')[:ntrain,::sub,::sub,:T_in]
train_u = reader.read_field('u')[:ntrain,::sub,::sub,T_in:T+T_in]

reader = MatReader(TEST_PATH)
test_a = reader.read_field('u')[-ntest:,::sub,::sub,:T_in]
test_u = reader.read_field('u')[-ntest:,::sub,::sub,T_in:T+T_in]




# make domain data
S       = int(64/sub)
gridx   = np.linspace(0.0, 1.0, S)
gridy   = np.linspace(0.0, 1.0, S)
gridt   = np.linspace(0.0, 10.0, T_in)
mat_x, mat_y, mat_t = np.meshgrid(gridx,gridy,gridt)
mat_x = torch.from_numpy(mat_x)
mat_y = torch.from_numpy(mat_y)
mat_t = torch.from_numpy(mat_t)
domain = torch.stack((mat_x, mat_y, mat_t), dim=-1).to(device)
domain = domain.float()








# Import data
train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(train_a, train_u), shuffle=True,  batch_size=n_batch)
test_loader  = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(test_a,  test_u),  shuffle=False, batch_size=n_batch)




print('done loading data')

################################################################
# training and evaluation
################################################################
batch_size = n_batch
learning_rate = wandb.config.get("learning_rate")

epochs = wandb.config.get("epochs")
step_size = wandb.config.get("step_size")
gamma = wandb.config.get("gamma")
weight_decay = wandb.config.get("weight_decay")



optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma,verbose=False)










# Set model to train
model.train()

mse_trn = []
orn_trn = []



print("training...")
# iterate over epochs
for epoch in range(epochs):

    print('Epoch {}/{}'.format(epoch, epochs - 1))
    print('-' * 20)

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        x, y = x.float(), y.float()
        optimizer.zero_grad()
        out, gramm = model(x, domain)
        gramm = gramm.to(device)
        MSE = torch.square(out.flatten() - y.flatten())
        uni = torch.eye(gramm.size()[0]).to(device)
        ORN = (gramm - uni)
        mse_s = torch.mean(MSE)
        orn_s = torch.mean((ORN.flatten())**2)
        mse_orn = mse_s + orn_s


        wandb.log({"MSE": mse_s, "Orthonormality": orn_s})

        mse_orn.backward()
        optimizer.step()

        # pp.update([[np.log(mse_s.cpu().detach().numpy()), np.log(orn_s.cpu().detach().numpy())]])

        mse_trn.append(mse_s.cpu().detach().numpy())
        orn_trn.append(orn_s.cpu().detach().numpy())

    scheduler.step()

    # only plot every 100 epochs
    if (((epoch + 1) % 100) == 0):
        fig, axs = plt.subplots(2,6)
        axs[0,0].imshow(y[0,:,:,int(0/5*T)].cpu().detach().numpy())
        axs[0,1].imshow(y[0,:,:,int(1/5*T)].cpu().detach().numpy())
        axs[0,2].imshow(y[0,:,:,int(2/5*T)].cpu().detach().numpy())
        axs[0,3].imshow(y[0,:,:,int(3/5*T)].cpu().detach().numpy())
        axs[0,4].imshow(y[0,:,:,int(4/5*T)].cpu().detach().numpy())
        axs[0,5].imshow(y[0,:,:,-1].cpu().detach().numpy())
        axs[1,0].imshow(out[0,:,:,int(0/5*T)].cpu().detach().numpy())
        axs[1,1].imshow(out[0,:,:,int(1/5*T)].cpu().detach().numpy())
        axs[1,2].imshow(out[0,:,:,int(2/5*T)].cpu().detach().numpy())
        axs[1,3].imshow(out[0,:,:,int(3/5*T)].cpu().detach().numpy())
        axs[1,4].imshow(out[0,:,:,int(4/5*T)].cpu().detach().numpy())
        axs[1,5].imshow(out[0,:,:,-1].cpu().detach().numpy())
        axs[0,0].set_title("T=0")
        axs[0,1].set_title("T=1/5")
        axs[0,2].set_title("T=2/5")
        axs[0,3].set_title("T=3/5")
        axs[0,4].set_title("T=4/5")
        axs[0,5].set_title("T=1")
        axs[0,0].set_ylabel("True output")
        axs[1,0].set_ylabel("Predicted output")

        wandb.log({"Predictions": fig})
        plt.close('all')






print("testing...")
# set model to evaluation
model.eval()
# test the model
with torch.no_grad():
        mse_tst = np.asarray([])
        orn_tst = np.asarray([])
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            x, y = x.float(), y.float()
            out, gramm = model(x, domain)
            gramm = gramm.to(device)
            ABS = torch.abs(out.flatten() - y.flatten())
            uni = torch.eye(gramm.size()[0]).to(device)
            ORN = (gramm - uni)

            mse_s = torch.mean(ABS)
            orn_s = torch.mean(torch.abs(ORN.flatten()))
            mse_tst = np.append(mse_tst,mse_s.cpu().detach().numpy())
            orn_tst = np.append(orn_tst,orn_s.cpu().detach().numpy())

            wandb.log({"Abs_err_test": mse_s})


print("saving model...")
# Path
# dir_name  = 'model_MNO_Din={}_Dout={}_H={}_NH={}_Dlift={}'.format(D_in,D_out,H,N_H,D_lift)
# path = os.path.join('/enc/rjjmackenbach/work/shared/models', dir_name)
# os.mkdir(path)
torch.save(model, 'model_MNO_Din={}_Dout={}_H={}_NH={}_Dlift={}'.format(D_in,D_out,H,N_H,D_lift))
with open('configs.pkl', 'wb') as f:
	pickle.dump(configs, f)
with open('configs.pkl', 'rb') as f:
	loaded_dict = pickle.load(f)
# torch.save(model, '/enc/rjjmackenbach/work/shared/models/model_MNO_Din={}_Dout={}_H={}_NH={}_Dlift={}/model'.format(D_in,D_out,H,N_H,D_lift))
# np.save('/enc/rjjmackenbach/work/shared/models/model_MNO_Din={}_Dout={}_H={}_NH={}_Dlift={}/mse_trn.npy'.format(D_in,D_out,H,N_H,D_lift), mse_trn)
# np.save('/enc/rjjmackenbach/work/shared/models/model_MNO_Din={}_Dout={}_H={}_NH={}_Dlift={}/orn_trn.npy'.format(D_in,D_out,H,N_H,D_lift), orn_trn)
# np.save('/enc/rjjmackenbach/work/shared/models/model_MNO_Din={}_Dout={}_H={}_NH={}_Dlift={}/mse_tst.npy'.format(D_in,D_out,H,N_H,D_lift), mse_tst)
# np.save('/enc/rjjmackenbach/work/shared/models/model_MNO_Din={}_Dout={}_H={}_NH={}_Dlift={}/orn_tst.npy'.format(D_in,D_out,H,N_H,D_lift), orn_tst)


print("done!")
