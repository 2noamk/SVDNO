import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.nn.parameter import Parameter
from timeit import default_timer

from utils import *

torch.manual_seed(0)
np.random.seed(0)
device = ('cuda' if torch.cuda.is_available() else 'cpu')

"""The MLP class, returns the eigenfunctions"""
class MLP(nn.Module):
    def __init__(self, in_channel, lifting_dim, num_eigenfunc, H, N_H):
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
        self.out_layer = nn.Linear(H, lifting_dim * num_eigenfunc)
        self.lifting_dim = lifting_dim
        self.num_eigenfunc = num_eigenfunc


        # the gaussian parameters:
        # offset (average)
        self.mu = torch.nn.Parameter(torch.tensor(0.))
        # Standard deviation
        self.sigma = torch.nn.Parameter(torch.tensor(1.))
        
    def forward(self, x):
        "Feedforward, nonlinearity is sinusoid"
        # x = batch_size, grid_size, in_channel
        # input layer + nonlinearity
        ax = x[...,1]
        # ax = batch_size, grid_size -> has grid values
        # print(x)
        x = self.in_layer(x)
        # x = batch_size, grid_size, H
        # hidden layers + nonlinearity
        for layer in self.hidden:
            x = torch.sin(2 * np.pi * layer(x))
        # output layer
        output_linear = self.out_layer(x)
        # output_linear = batch_size, grid_size, lifting_dim * num_eigenfunc
        
        singular_functions = output_linear.view(
            output_linear.shape[0],  # batch_size
            output_linear.shape[1],  # grid_size
            self.lifting_dim,
            self.num_eigenfunc)      # → (b, n, d, l)
        
        singular_functions = singular_functions.permute(0, 2, 3, 1) # → (b, d, l, n)
        
        # We tack on a Gaussian in the a(x) direction to ensure
        # that the integral over the domain converges.
        # i.e; when multiplying the functions phi(ax) by exp(-((ax-mu)/sigma)^2),
        # we ensure that as the grid ax->inf phi(ax) wont be able to go to inf since exp(-((ax-mu)/sigma)^2)->0 
        # and exp move faster than sin(2pi * layer(x))
        # the mu and sigma represent were the functions will be more exprassive (exp(0)=1), 
        # and as they deviate from mu, there value will go to 0.
        ax_tens = torch.einsum('bn,bdln->bdln', ax, torch.ones_like(singular_functions))
        singular_functions = singular_functions * torch.exp( - torch.square((ax_tens-self.mu)/self.sigma))
        # singular_functions = (b=batch_size, d=lifting_dim, l=num_eigenfunc, n=grid_size)
        return singular_functions, torch.abs(self.sigma), self.mu

class MLP1(nn.Module):
    def __init__(self, in_channel, lifting_dim, num_eigenfunc, H, N_H, kernel_size=3):
        """
        TCN version of the MLP generating the eigenfunctions.

        in_channel    - input dimensionality (e.g., 2 for (a(x), x))
        lifting_dim   - latent dim
        num_eigenfunc - number of eigenfunctions
        H             - hidden channel size (conv output channels)
        N_H           - number of TCN layers
        kernel_size   - kernel size for convolutions
        """
        super(MLP, self).__init__()

        self.in_layer = nn.Conv1d(in_channel, H, kernel_size=1)  # pointwise conv

        self.hidden = nn.ModuleList()
        for i in range(N_H):
            dilation = 2 ** i
            padding = (kernel_size - 1) * dilation // 2  # 'same' padding
            self.hidden.append(
                nn.Conv1d(H, H, kernel_size=kernel_size, dilation=dilation, padding=padding)
            )

        self.out_layer = nn.Conv1d(H, lifting_dim * num_eigenfunc, kernel_size=1)
        self.lifting_dim = lifting_dim
        self.num_eigenfunc = num_eigenfunc

        self.mu = nn.Parameter(torch.tensor(0.))
        self.mu.requires_grad = True
        self.sigma = nn.Parameter(torch.tensor(1.))

    def forward(self, x):
        # x: (batch, grid, in_channel)
        ax = x[..., 1]  # (batch, grid)

        x = x.permute(0, 2, 1)  # (batch, in_channel, grid)

        x = self.in_layer(x)  # (batch, H, grid)
        for conv in self.hidden:
            x = torch.sin(2 * np.pi * conv(x))  # (batch, H, grid)

        x = self.out_layer(x)  # (batch, lifting_dim * num_eigenfunc, grid)
        x = x.permute(0, 2, 1)  # (batch, grid, lifting_dim * num_eigenfunc)

        # Reshape to (batch, grid, d, l)
        singular_functions = x.view(
            x.shape[0],  # batch
            x.shape[1],  # grid
            self.lifting_dim,
            self.num_eigenfunc
        ).permute(0, 2, 3, 1)  # → (b, d, l, n)

        ax_tens = torch.einsum('bn,bdln->bdln', ax, torch.ones_like(singular_functions))
        singular_functions = singular_functions * torch.exp(-torch.square((ax_tens - self.mu) / self.sigma))

        return singular_functions, torch.abs(self.sigma), self.mu

def compute_gram_matrix(phi, x_grid):
    """
    phi: Tensor of shape (b, d, l, n)
    x_grid: Tensor of shape (n,) — fixed integration grid
    Returns: Gram matrix of shape (b, l, l)
    """
    # Step 1: Compute inner products over (d, n)
    phi_inner = torch.einsum('bdln,bdmn->blmn', phi, phi)  # shape: (b, l, l, n)

    # Step 2: Broadcast fixed x_grid
    # (n,) → (1, 1, 1, n) → repeat to (b, l, l, n)
    integration_domain = x_grid[None, None, None, :].repeat(phi.shape[0], phi_inner.shape[1], phi_inner.shape[2], 1)

    # Step 3: Integrate over n (grid size)
    gram_matrix = torch.trapz(phi_inner, integration_domain, dim=-1)  # shape: (b, l, l)

    return gram_matrix

"""The kernel operator class, maps v_{t} to v_{t+1}"""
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
        self.singular_vals = Parameter(torch.randn(num_eigenfunc, num_eigenfunc))
        # self.singular_vals.requires_grad = True
        
    def forward(self, v_t, phi, psi, domain):
        # First calculate inner product of phi * v_t 
        # construct integrand-tensor  
        # v_t = (batch_size = b, lifting_dim = d, grid_size = n)
        # phi = (batch_size = b, num_eigenfunc = l, lifting_dim = d, grid_size = n)
        # integrand = (batch_size = b, num_eigenfunc = l, grid_size = n)
        # multiply for fixed b, n: v_t[b,:,n] with dim d, phi[b,:,:,n] with dim l, 
        # outer product: phi[b,:,n] * v_t[b,:,n] - has dim: bln
        integrand = torch.einsum('bldn,bdn->bln', phi, v_t)        
        
        # construct domain-of-integration tensor
        # torch.ones_like(integrand) - a matrix of ones with integrand dimention
        # domain = (batch_size = b, grid_size = n)
        # The value from domain[b, n] is replicated along the l dimension, 
        # so every element in the slice integration_domain[b, :, n] equals domain[b, n].
        integration_domain = torch.einsum('bn, bln->bln', domain, torch.ones_like(integrand))
        
        # performs integration using the trapezoidal rule along the grid dim, dim 2, n, (start at dim 0).
        # integral = (batch_size = b, num_eigenfunc = l)
        integral = torch.trapz(integrand, integration_domain, dim=2)
        
        # calculate singular_values |self.singular_vals| * integral 
        # self.singular_vals[:,:] * integral[b, :], where b (batch size) stays but the inner dim of the integral l is multiplied from left by sigma
        intermedidiate = torch.einsum('lm, bm->bl', self.singular_vals, integral)
        
        # calculate sat the end by psi 
        # psi = (batch_size = b, lifting_dim = d, num_eigenfunc = l, grid_size = n)
        # mercer_kernel = (batch_size = b, lifting_dim = d, grid_size = n)
        mercer_kernel = torch.einsum('bdln, bl->bdn', psi, intermedidiate)
        
        # Do final non-linearity to find full kernel operation
        output = F.gelu((self.w_lin(v_t.permute(0,2,1))).permute(0,2,1) + mercer_kernel)

        return output

"""The full model"""
class MNO_Net_Gramm(nn.Module):
    def __init__(self, in_channel, num_eigenfunc, H, N_H, lifting_dim, grid_range, grid_size, kernel_layers=4):
        super(MNO_Net_Gramm, self).__init__()

        self.grid_range = grid_range 
        self.full_x_grid = torch.linspace(0, grid_range, grid_size).to(device)

        self.kernel_layers = kernel_layers
        
        # The MLP
        self.MNO_MLP_phi = MLP(in_channel, lifting_dim, num_eigenfunc, H, N_H)
        self.MNO_MLP_psi = MLP(in_channel, lifting_dim, num_eigenfunc, H, N_H)
        

        # The kernel operator
        self.MNO_KO  = kernel_operator(lifting_dim, num_eigenfunc)

        # The input lift
        self.lift  = nn.Linear(2, lifting_dim) # input channel is 2: (x, a(x))

        # The output projection
        self.fc1 = nn.Linear(lifting_dim, 2*lifting_dim)
        self.fc2 = nn.Linear(2*lifting_dim, 1)

    def forward(self, a, x_res=100, ax_res=100, n_sigma=2):
        # a = (batch_size, grid_size, 1)
        grid = self.get_grid(a.shape, a.device)
        # grid = (batch_size, grid_size, 1)
        z = torch.cat((a, grid), dim=-1)
        # z = (batch_size, grid_size, 2) (2: (a(x), x))
        
        domain = z[...,1]
        # domain = (batch_size, grid_size)
        
        # lift input to construct v
        v = torch.einsum('...ij->...ji', self.lift(z))
        # v = (batch_size = b, lifting_dim = d, grid_size = n)
        
        # constructing the eigenfunctions
        phi_t, sigma_phi, mu_phi  = (self.MNO_MLP_phi(z)) 
        # phi_t = batch_size, lifting_dim, num_eigenfunc, grid_size
        # לשכפל בכמות הבאצ׳ים
        
        gramm_phi = compute_gram_matrix(phi_t, self.full_x_grid)
        # gramm_phi = (batch_size = b, num_eigenfunc = l, num_eigenfunc = l)
        
        # gramm_phi = self.MNO_GRM(x_res, ax_res, n_sigma, sigma_phi.item(), mu_phi.item())
        # gramm = num_eigenfunc, num_eigenfunc
        
        phi = torch.einsum('bdln->bldn', phi_t)
        # phi = (batch_size = b, num_eigenfunc = l, lifting_dim = d, grid_size = n)
        
        # constructing the eigenfunctions
        psi, sigma_psi, mu_psi  = (self.MNO_MLP_psi(z))
        # psi = (batch_size = b, lifting_dim = d, num_eigenfunc = l, grid_size = n)
        
        # construct the gramm matrix
        # gramm_psi = self.MNO_GRM(x_res, ax_res, n_sigma, sigma_psi.item(), mu_psi.item())
        
        gramm_psi = compute_gram_matrix(psi, self.full_x_grid)
        # gramm_psi = (batch_size = b, num_eigenfunc = l, num_eigenfunc = l)
        

        for _ in range(self.kernel_layers):
            v = self.MNO_KO(v, phi, psi, domain)

        # permute for final projections
        v = v.permute(0,2,1)
        # final projecting function
        v = self.fc1(v)
        v = F.softplus(v)
        output = self.fc2(v)

        return output, gramm_phi, gramm_psi

    def get_grid(self, shape, device):
            # The grid of the solution
            batchsize, size_x = shape[0], shape[1]
            gridx = torch.tensor(np.linspace(0, self.grid_range, size_x), dtype=torch.float)
            gridx = gridx.reshape(1, size_x, 1).repeat([batchsize, 1, 1])
            return gridx.to(device)


def train_and_test(model, x_test, y_test, train_loader, test_loader, ntrain, ntest, epochs, batch_size,
                   learning_rate, step_size, gamma, 
                   plot=False, save_model=False):
    
    """ Training and testing """
    # optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-6)    
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma, verbose=False)

    myloss = LpLoss(size_average=False)
    
    train_loss = torch.zeros(epochs)
    test_loss = torch.zeros(epochs)
    for ep in range(epochs):
        model.train()
        t1 = default_timer()
        train_mse = 0
        train_l2 = 0
        train_orn = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            # x = batch_size, grid_size, 1, y = batch_size, grid_size
            optimizer.zero_grad()
            out, gramm_phi, gramm_psi = model(x)
            # out = batch_size, grid_size, 1, gramm_phi, gramm_psi = batch_size, num_eig, num_eig

            mse = F.mse_loss(out.view(batch_size, -1), y.view(batch_size, -1))
            l2 = myloss(out.view(batch_size, -1), y.view(batch_size, -1))
            # l2.backward() # l2 relative loss
                        
            uni = torch.eye(gramm_phi.size()[1]).to(device) # gramm_phi = b, l, l
            orn_phi = torch.mean(((gramm_phi.to(device) - uni).flatten())**2)
            orn_psi = torch.mean(((gramm_psi.to(device) - uni).flatten())**2)
            orn_s = orn_phi + orn_psi
            
            # l2_orn = l2 + orn_s
            # l2_orn.backward()
            mse_orn = mse + orn_s
            mse_orn.backward()

            optimizer.step()
            train_mse += mse.item()
            train_l2 += l2.item()
            train_orn += orn_s.item()
         
        scheduler.step() # !!!  
        
        model.eval()
        test_l2 = 0.0
        test_orn = 0.0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)

                out, gramm_phi, gramm_psi = model(x)
                test_l2 += myloss(out.view(batch_size, -1), y.view(batch_size, -1)).item()
                
                uni = torch.eye(gramm_phi.size()[1]).to(device)
                orn_phi = torch.mean(((gramm_phi.to(device) - uni).flatten())**2)
                orn_psi = torch.mean(((gramm_psi.to(device) - uni).flatten())**2)
                orn_s = orn_phi + orn_psi
                test_orn += orn_s.item()

        train_mse /= len(train_loader)
        train_l2 /= ntrain
        train_orn /= ntrain
        test_l2 /= ntest
        test_orn /= ntest
        
        train_loss[ep] = train_l2
        test_loss[ep] = test_l2

        t2 = default_timer()
        print('Epoch-{}, Time-{:0.4f}, Train-MSE-{:0.4f}, Train-orn-{:0.4f}, Train-L2-{:0.4f}, Test-orn-{:0.4f}, Test-L2-{:0.4f}'
            .format(ep, t2-t1, train_mse, train_orn, train_l2, test_orn, test_l2))
        
    """ Prediction """
    pred = []
    test_e = []
    test_mse = []
    test_orn = []
    batch_size = 1
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=1, shuffle=False)
    with torch.no_grad():
        
        index = 0
        for x, y in test_loader:
            test_l2 = 0 
            x, y = x.to(device), y.to(device)

            out, gramm_phi, gramm_psi = model(x)
            test_l2 = myloss(out.view(batch_size, -1), y.view(batch_size, -1)).item()
            mse = torch.mean(torch.square(out.view(batch_size, -1) -y.view(batch_size, -1)))

            
            uni = torch.eye(gramm_phi.size()[1]).to(device)
            orn_phi = torch.mean(((gramm_phi.to(device) - uni).flatten())**2)
            orn_psi = torch.mean(((gramm_psi.to(device) - uni).flatten())**2)
            orn_s = orn_phi + orn_psi
            
            test_orn.append(orn_s)

            test_e.append(test_l2)
            test_mse.append( mse )
            pred.append(out)
            print("Batch-{}, Test-loss-{:0.6f}, Test-orn-{:0.6f}".format(index, test_l2, test_orn[-1]))
            index += 1

    pred = torch.cat((pred))
    test_e = torch.tensor((test_e)) 
    test_orn = torch.tensor((test_orn))  
    test_mse = torch.tensor((test_mse))
    print('Mean Error:', 100*torch.mean(test_e).numpy())
    print('Orn Error:', torch.mean(test_orn).numpy())
    print('MSE Error:', 100*torch.mean(test_mse).numpy())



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
        torch.save(model, 'home/noam.koren/multiTS/PDE/neural_operator/Mercer-Neural-Operator-master/models/burgers_v2p1')
        scipy.io.savemat(
            'home/noam.koren/multiTS/PDE/neural_operator/Mercer-Neural-Operator-master/results/mno_results_burgers_v2p1.mat', 
            mdict={'x_test':x_test.cpu().numpy(),
                'y_test':y_test.cpu().numpy(),
                'pred':pred.cpu().numpy(),  
                'test_e':test_e.cpu().numpy()}
            )


    return test_e, test_orn

""" Read data """
def read_data(data_path, ntrain, ntest, sub, batch_size):
    dataloader = MatReader(data_path)
    x_data = dataloader.read_field('a')[:,::sub] # x_data = [2048, grid_size]
    y_data = dataloader.read_field('u')[:,::sub]


    # f = h5py.File('/home/noam.koren/multiTS/PDE/data/burgers_v1000_t200_r1024_N2048.mat')

    # # input data [domain_idx,run_idx]
    # x_data = torch.from_numpy(f['input'][:,:].astype(np.float32)).T
    # # output data [domain_idx,t_idx,run_idx]
    # y_data = torch.from_numpy(f['output'][:,-1,:].astype(np.float32)).T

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

""" Model configurations """
data_path = '/home/noam.koren/multiTS/PDE/data/burgers_data_R10.mat'
ntrain = 1000
ntest = 100

batch_size = 20
learning_rate = 0.001

epochs = 500
step_size = 100   # weight-decay step size
gamma = 0.5      # weight-decay rate

num_eigenfunc = 6       
H = 128           # hidden layer dimensionality
N_H = 3          # number of hidden layers
lifting_dim = 64 # the latent dimensionality

sub = 2**3       # subsampling rate
grid_size = 2**13 // sub # total grid size divided by the subsampling rate
grid_range = 1
in_channel = 2   # (a(x), x) for this case

# SVD Parameters: num_eigenfunc=6, H=128, N_H=3, lifting_dim=64, learning_rate=0.001
# Mean Error: 3.14410662651062,  

iterations = epochs*(ntrain//batch_size)

x_test, y_test, train_loader, test_loader = read_data(data_path, ntrain, ntest, sub, batch_size)
for learning_rate in [0.001, 0.01, 0.0001]:
# for num_eigenfunc in range(8, 9):
#     for H in [32, 64, 128, 256]:
#         for N_H in range(2, 8):
#             for lifting_dim in [32, 64, 128, 256]:
    model = MNO_Net_Gramm(
        in_channel=in_channel,
        num_eigenfunc=num_eigenfunc, 
        H=H, 
        N_H=N_H, 
        lifting_dim=lifting_dim,
        grid_range=grid_range,
        grid_size=grid_size,
        ).to(device)
        
    test_e, test_orn = train_and_test(
        model=model, 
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
        )

    with open("/home/noam.koren/multiTS/PDE/neural_operator/Mercer-Neural-Operator-master/new_svd_log.txt", "a") as log_file:
            log_file.write(
                f"SVD Parameters: \
                num_eigenfunc={num_eigenfunc}, H={H}, N_H={N_H}, lifting_dim={lifting_dim}, learning_rate={learning_rate}\n\
                Mean Error: {100*torch.mean(test_e).numpy()}, \
                ORN Error: {100*torch.mean(test_orn).numpy()}\n")
            log_file.flush()
