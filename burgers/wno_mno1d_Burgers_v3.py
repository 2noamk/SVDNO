import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.nn.parameter import Parameter
from timeit import default_timer

from neural_operator.svd_op.results.utils import *
import sys

sys.path.append("/home/noam.koren/multiTS/PDE/Wavelet-Neural-Operator-for-pdes/")
from wavelet_convolution_v3 import WaveConv1d

torch.manual_seed(0)
np.random.seed(0)
device = ('cuda' if torch.cuda.is_available() else 'cpu')

"""The MLP class, returns the eigenfunctions"""
class MLP(nn.Module):
    def __init__(self, in_channel, num_eigenfunc, H, N_H):
        """
        The MLP generating the eigenfunctions. Has several hyperparameters:
        in_channel    - input dimensionality
        num_eigenfunc   - output dimensionality (i.e. number of eigenfunctions)
        H       - hidden layer dimensionality
        N_H     - number of hidden layers
        """
        super(MLP, self).__init__()

        # input layer
        self.in_layer = nn.Linear(in_channel,H)

        # hidden layer
        self.hidden = nn.ModuleList()
        for k in range(N_H):
            self.hidden.append(nn.Linear(H, H))

        # Output layer
        self.out_layer = nn.Linear(H, num_eigenfunc)

        # the gaussian parameters:
        # offset (average)
        self.mu = torch.nn.Parameter(torch.tensor(0.))
        self.mu.requires_grad = True
        # Standard deviation
        self.sigma = torch.nn.Parameter(torch.tensor(1.))
        self.sigma.requires_grad = True

    def forward(self, x):
        "Feedforward, nonlinearity is sinusoid"
        # input layer + nonlinearity
        ax = x[...,1]
        x = self.in_layer(x)
        # hidden layers + nonlinearity
        for layer in self.hidden:
            x = torch.sin(2 * np.pi * layer(x))
        # output layer
        output_linear = self.out_layer(x)
        # We tack on a Gaussian in the a(x) direction to ensure
        # that the integral over the domain converges
        ax_tens = torch.einsum('...j,...ji->...ji',ax,torch.ones_like(output_linear))
        output = output_linear * torch.exp( - torch.square((ax_tens-self.mu)/self.sigma))

        return output, torch.abs(self.sigma), self.mu

"""The kernel operator class, maps v_{t} to v_{t+1}."""
class kernel_operator(nn.Module):
    def __init__(self, lifting_dim, num_eigenfunc):
        """
        The kernel operator. Maps v_{t} to v_{t+1}.
        Has hyperparameters
        lifting_dim  - the latent dimensionality
        num_eigenfunc   - the number of eigenfunctions
        """
        super(kernel_operator, self).__init__()

        # linear transform
        self.w_lin = nn.Linear(lifting_dim, lifting_dim)

        # kernel parameterisation
        self.mp = Parameter(torch.randn(num_eigenfunc, lifting_dim, lifting_dim))
        self.mp.requires_grad = True

    def forward(self, v_t, phi, domain):
        "Feedforward, nonlinearity is ReLU"
        ## First calculate inner product of v_t and phi
        # construct integrand-tensor  
        # v_t = (batch_size = n, lifting_dim = i, grid_size = j), 
        # phi = (batch_size = n, num_eigenfunc = k, grid_size = j)
        # integrand = (batch_size = n, lifting_dim = i, num_eigenfunc = k, grid_size = j)
        # multiply for fixed n, j: v_t[n,:,j] with dim i, phi[n,:,j] with dim k, 
        # outer product: v_t[n,:,j]* phi[n,:,j] - has dim: i*k
        integrand = torch.einsum('nij,nkj->nikj', v_t, phi)
        
        # construct domain-of-integration tensor
        # torch.ones_like(integrand) - a matrix of ones with integrand dimention
        # domain = (batch_size = n, grid_size = j)
        # The value from domain[n, j] is replicated along the i and k dimensions, 
        # so every element in the slice integration_domain[n, :, :, j] equals domain[n, j].
        integration_domain = torch.einsum('nj,nikj->nikj', domain, torch.ones_like(integrand))
        
        
        # integral[latent_dimension_idx, eigenfunction_idx]
        # performs integration using the trapezoidal rule along the grid dim, dim 3, j, (start at dim 0).
        # integral = (batch_size = n, lifting_dim = i, num_eigenfunc = k)
        integral = torch.trapz(integrand, integration_domain, dim=3)
        
        ## Now calculate the kernel via mercer
        #  transform with mercer parameters
        mercer_kernel = torch.einsum('lij,nlx,njl->nix', self.mp, phi, integral)
        # mercer_kernel = torch.einsum('kli,nkj,nik->nlj', self.mp, phi, integral)

        # Do final non-linearity to find full kernel operation
        output = F.relu((self.w_lin(v_t.permute(0,2,1))).permute(0,2,1) + mercer_kernel)

        return output

class gramm_matrix(nn.Module):
    def __init__(self,in_channel, num_eigenfunc, H, N_H):
        """
        Returns the Gramm matrix
        """
        super(gramm_matrix, self).__init__()

        self.MNO_MLP = MLP(in_channel, num_eigenfunc, H, N_H)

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

class WNO1d(nn.Module):
    def __init__(self, width, level, layers, size, wavelet, in_channel, grid_range, omega, padding=0):
        super(WNO1d, self).__init__()

        """
        The WNO network. It contains l-layers of the Wavelet integral layer.
        1. Lift the input using v(x) = self.fc0 .
        2. l-layers of the integral operators v(j+1)(x) = g(K.v + W.v)(x).
            --> W is defined by self.w; K is defined by self.conv.
        3. Project the output of last layer using self.fc1 and self.fc2.
        
        Input : 2-channel tensor, Initial condition and location (a(x), x)
              : shape: (batchsize * x=s * c=2)
        Output: Solution of a later timestep (u(x))
              : shape: (batchsize * x=s * c=1)
              
        Input parameters:
        -----------------
        width : scalar, lifting dimension of input
        level : scalar, number of wavelet decomposition
        layers: scalar, number of wavelet kernel integral blocks
        size  : scalar, signal length
        wavelet: string, wavelet filter
        in_channel: scalar, channels in input including grid
        grid_range: scalar (for 1D), right support of 1D domain
        padding   : scalar, size of zero padding
        """

        self.level = level
        self.width = width
        self.layers = layers
        self.size = size
        self.wavelet = wavelet
        self.omega = omega
        self.in_channel = in_channel
        self.grid_range = grid_range 
        self.padding = padding
        
        self.conv = nn.ModuleList()
        self.w = nn.ModuleList()
        self.fc0 = nn.Linear(self.in_channel, self.width) # input channel is 2: (a(x), x)
        for i in range( self.layers ):
            self.conv.append( WaveConv1d(self.width, self.width, self.level, size=self.size,
                                         wavelet=self.wavelet, omega=self.omega) )
            self.w.append( nn.Conv1d(self.width, self.width, 1) )
        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)
        x = self.fc0(x)              # Shape: Batch * x * Channel
        x = x.permute(0, 2, 1)       # Shape: Batch * Channel * x
        if self.padding != 0:
            x = F.pad(x, [0,self.padding]) 
        
        for index, (convl, wl) in enumerate( zip(self.conv, self.w) ):
            x = convl(x) + wl(x) 
            if index != self.layers - 1:   # Final layer has no activation    
                x = F.mish(x)        # Shape: Batch * Channel * x 
                
        if self.padding != 0:
            x = x[..., :-self.padding] 
        x = x.permute(0, 2, 1)       # Shape: Batch * x * Channel
        x = F.mish( self.fc1(x) )    # Shape: Batch * x * Channel
        x = self.fc2(x)              # Shape: Batch * x * Channel
        return x

    def get_grid(self, shape, device):
        # The grid of the solution
        batchsize, size_x = shape[0], shape[1]
        gridx = torch.tensor(np.linspace(0, self.grid_range, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1).repeat([batchsize, 1, 1])
        return gridx.to(device)

"""The full model"""
class MNO_Net_Gramm(nn.Module):
    def __init__(self, in_channel, num_eigenfunc, H, N_H, lifting_dim, grid_range, kernel_layers=4):
        super(MNO_Net_Gramm, self).__init__()
        """
        The total network. We've hardcoded 4 kernel layers here
        """
        
        self.grid_range = grid_range 
        self.kernel_layers = kernel_layers
        # The MLP
        self.MNO_MLP = MLP(in_channel, num_eigenfunc, H, N_H)

        # The kernel operator
        self.MNO_KO  = kernel_operator(lifting_dim, num_eigenfunc)

        # The gramm matrix generator
        self.MNO_GRM = gramm_matrix(in_channel, num_eigenfunc, H, N_H)

        # The input lift
        self.lift  = nn.Linear(2, lifting_dim) # input channel is 2: (x, a(x))

        # The output projection
        self.fc1 = nn.Linear(lifting_dim, 2*lifting_dim)
        self.fc2 = nn.Linear(2*lifting_dim, 1)

    def forward(self, z, x_res=100, ax_res=100, n_sigma=2):
        # z = (batch_size, grid_size, 1)
        grid = self.get_grid(z.shape, z.device)
        z = torch.cat((z, grid), dim=-1)
        # z = (batch_size, grid_size, 2)
        
        domain = z[...,0]
        # domain = (batch_size, grid_size)
        
        # lift input to construct v
        v = torch.einsum('...ij->...ji', self.lift(z))

        # constructing the eigenfunctions
        phi_t, sigma, mu  = (self.MNO_MLP(z))
        phi = torch.einsum('...ij->...ji', phi_t)
        # construct the gramm matrix
        gramm = self.MNO_GRM(x_res, ax_res, n_sigma, sigma.item(), mu.item())


        for _ in range(self.kernel_layers):
            v = self.MNO_KO(v, phi, domain)

        # permute for final projections
        v = v.permute(0,2,1)
        # final projecting function
        v = self.fc1(v)
        v = F.softplus(v)
        output = self.fc2(v)
        
        return output, gramm

    def get_grid(self, shape, device):
            # The grid of the solution
            batchsize, size_x = shape[0], shape[1]
            gridx = torch.tensor(np.linspace(0, self.grid_range, size_x), dtype=torch.float)
            gridx = gridx.reshape(1, size_x, 1).repeat([batchsize, 1, 1])
            return gridx.to(device)

""" Read data """
def read_data(data_path, ntrain, ntest, sub, batch_size):
    dataloader = MatReader(data_path)
    x_data = dataloader.read_field('a')[:,::sub]
    y_data = dataloader.read_field('u')[:,::sub]

    x_train = x_data[:ntrain,:]
    y_train = y_data[:ntrain,:]
    x_test = x_data[-ntest:,:]
    y_test = y_data[-ntest:,:]

    x_train = x_train[:, :, None]
    x_test = x_test[:, :, None]

    train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train),
                                            batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test),
                                            batch_size=batch_size, shuffle=False)
    return x_test, y_test, train_loader, test_loader

def train_and_test(mno_model, wno_model, x_test, y_test, train_loader, test_loader, ntrain, 
                   ntest, epochs, batch_size, learning_rate, step_size, gamma, 
                   alpha=0.0, alpha_growth_rate=0.05, wno_stable_epoch=500,
                   plot=False, save_model=False):
    
    optimizer = torch.optim.Adam(list(mno_model.parameters()) + list(wno_model.parameters()),
                                lr=learning_rate, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    myloss = LpLoss(size_average=False)   

    train_loss = torch.zeros(epochs)
    test_loss = torch.zeros(epochs)

    for ep in range(epochs):
        mno_model.train()
        wno_model.train()
        t1 = default_timer()
        train_mse = 0
        train_l2 = 0
        train_orn = 0

        if ep == wno_stable_epoch:
            for param in wno_model.parameters():
                param.requires_grad = False
            optimizer = torch.optim.Adam(mno_model.parameters(), lr=learning_rate, weight_decay=1e-6)
        
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            out_mno, gramm = mno_model(x)
            out_wno = wno_model(x)

            out = alpha * out_mno + (1 - alpha) * out_wno

            mse = F.mse_loss(out.view(batch_size, -1), y.view(batch_size, -1))
            l2 = myloss(out.view(batch_size, -1), y.view(batch_size, -1))

            gramm = gramm.to(device)
            uni = torch.eye(gramm.size()[0]).to(device)
            orn_s = torch.mean(((gramm - uni).flatten())**2)
            
            l2_orn = l2 + orn_s
            l2_orn.backward()

            optimizer.step()
            train_mse += mse.item()
            train_l2 += l2.item()
            train_orn += orn_s.item()

        if epochs % 2 == 0:
            alpha = min(0.5, alpha + alpha_growth_rate)

        scheduler.step()
        mno_model.eval()
        wno_model.eval()
        test_l2 = 0.0
        test_orn = 0.0

        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)

                out_mno, gramm  = mno_model(x)
                out_wno = wno_model(x)

                out = alpha * out_mno + (1 - alpha) * out_wno

                test_l2 += myloss(out.view(batch_size, -1), y.view(batch_size, -1)).item()

                gramm = gramm.to(device)
                uni = torch.eye(gramm.size()[0]).to(device)
                test_orn += torch.mean(((gramm - uni).flatten())**2)

        train_mse /= len(train_loader)
        train_l2 /= ntrain
        train_orn /= ntrain
        test_l2 /= ntest
        test_orn /= ntest

        train_loss[ep] = train_l2
        test_loss[ep] = test_l2

        t2 = default_timer()
        print('Epoch-{}, Alpha-{:0.2f}, Time-{:0.4f}, Train-MSE-{:0.4f}, Train-orn-{:0.4f}, Train-L2-{:0.4f}, Test-orn-{:0.4f}, Test-L2-{:0.4f}'
            .format(ep, alpha, t2-t1, train_mse, train_orn, train_l2, test_orn, test_l2))

    """ Prediction """
    pred = []
    test_e = []
    test_orn = []
    with torch.no_grad():
        
        index = 0
        for x, y in test_loader:
            test_l2 = 0 
            x, y = x.to(device), y.to(device)

            out_mno, gramm  = mno_model(x)
            out_wno = wno_model(x)
            
            out = alpha * out_mno + (1 - alpha) * out_wno

            test_l2 = myloss(out.view(batch_size, -1), y.view(batch_size, -1)).item()

            gramm = gramm.to(device)
            uni = torch.eye(gramm.size()[0]).to(device)
            test_orn.append(torch.mean(((gramm - uni).flatten())**2)/batch_size)

            test_e.append(test_l2)
            pred.append(out)
            print("Batch-{}, Test-loss-{:0.6f}, Test-orn-{:0.6f}".format(index, test_l2/batch_size, test_orn[-1]))
            index += 1

    pred = torch.cat((pred))
    test_e = torch.tensor((test_e)) 
    test_orn = torch.tensor((test_orn))  
    print('Mean Error:', 100*torch.mean(test_e).numpy())
    print('Orn Error:', 100*torch.mean(test_orn).numpy())

    """ Plotting """  
    if plot:
        plt.rcParams['font.size'] = 14
        plt.rcParams['mathtext.fontset'] = 'dejavuserif'

        colormap = plt.cm.jet  
        colors = [colormap(i) for i in np.linspace(0, 1, 5)]
        figure7 = plt.figure(figsize=(10, 5), dpi=300)
        index = 0
        for i in range(y_test.shape[0]):
            if i % 20 == 1:
                plt.plot(y_test[i, :].cpu().numpy(), color=colors[index], label='Actual')
                plt.plot(pred[i, :].cpu().numpy(), '--', color=colors[index], label='Prediction')
                index += 1

        plt.legend(ncol=5, loc=3, borderaxespad=0.1, columnspacing=0.75, handletextpad=0.25)
        plt.grid(True, alpha=0.35)
        plt.ylim([-1, 1])
        plt.margins(0)
        plt.xlabel('Space ($x$)')
        plt.ylabel('$u$($x$)')
        plt.title('Mean Error: {:0.4f}%'.format(100 * torch.mean(test_e).numpy()), fontweight='bold')

        # Save the figure instead of displaying it
        plt.savefig("/home/noam.koren/multiTS/PDE/neural_operator/Mercer-Neural-Operator-master/plots/burgers/plot.png", dpi=300, bbox_inches='tight')

        # Optionally, close the figure to free up memory
        plt.close(figure7)


    """
    For saving the trained model and prediction data
    """
    if save_model:
        torch.save(mno_model, 'home/noam.koren/multiTS/PDE/neural_operator/Mercer-Neural-Operator-master/models/burgers_v2p1')
        scipy.io.savemat(
            'home/noam.koren/multiTS/PDE/neural_operator/Mercer-Neural-Operator-master/results/mno_results_burgers_v2p1.mat', 
            mdict={'x_test':x_test.cpu().numpy(),
                'y_test':y_test.cpu().numpy(),
                'pred':pred.cpu().numpy(),  
                'test_e':test_e.cpu().numpy()}
            )

    return test_e, test_orn

""" Model configurations """

data_path = '/home/noam.koren/multiTS/PDE/data/burgers_data_R10.mat'
ntrain = 1000
ntest = 100

batch_size = 20
learning_rate = 0.001

epochs = 1000
step_size = 50   # weight-decay step size
gamma = 0.5      # weight-decay rate

num_eigenfunc = 9       
H = 32           # hidden layer dimensionality
N_H = 5          # number of hidden layers
lifting_dim = 64 # the latent dimensionality

sub = 2**3       # subsampling rate
grid_size = 2**13 // sub # total grid size divided by the subsampling rate
grid_range = 1
in_channel = 2   # (a(x), x) for this case

alpha = 0.0  
alpha_growth_rate = 0.01
wno_stable_epoch = 500

wavelet = 'db2'  # wavelet basis function
level = 5        # lavel of wavelet decomposition
width = 40       # uplifting dimension
layers = 4       # no of wavelet layers

x_test, y_test, train_loader, test_loader = read_data(data_path, ntrain, ntest, sub, batch_size)

# for epochs in range(900, 1000, 100):
#     for wno_stable_epoch in range(100, 500, 100):
#         for alpha_growth_rate in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
epochs = 400
wno_stable_epoch = 100
mno_model = MNO_Net_Gramm(
    in_channel=in_channel,
    num_eigenfunc=num_eigenfunc, 
    H=H, 
    N_H=N_H, 
    lifting_dim=lifting_dim,
    grid_range=grid_range,
    ).to(device)

wno_model = WNO1d(
    width=width, 
    level=level, 
    layers=layers, 
    size=grid_size, 
    wavelet=wavelet,
    in_channel=in_channel, 
    grid_range=grid_range, 
    omega=4
    ).to(device)

test_e, test_orn = train_and_test(
    mno_model=mno_model,
    wno_model=wno_model,  
    x_test=x_test,
    y_test=y_test,
    train_loader=train_loader,
    test_loader=test_loader, 
    ntrain=ntrain, 
    ntest=ntest, 
    epochs=epochs,
    batch_size=batch_size,
    learning_rate=learning_rate, 
    step_size=step_size, 
    gamma=gamma,
    alpha=alpha,
    alpha_growth_rate=alpha_growth_rate,
    wno_stable_epoch=wno_stable_epoch
    )

with open("/home/noam.koren/multiTS/PDE/neural_operator/Mercer-Neural-Operator-master/training_mno_new_log.txt", "a") as log_file:
    log_file.write(
        f"WNO MNO, \
        Parameters:\
        epochs={epochs}, wno_stable_epoch={wno_stable_epoch}, alpha={alpha}, alpha_growth_rate={alpha_growth_rate}\n\
        num_eigenfunc={num_eigenfunc}, H={H}, N_H={N_H}, lifting_dim={lifting_dim}, learning_rate={learning_rate} \n\
        Mean Error: {100*torch.mean(test_e).numpy()}, \
        ORN Error: {100*torch.mean(test_orn).numpy()}\n")
    log_file.flush()
