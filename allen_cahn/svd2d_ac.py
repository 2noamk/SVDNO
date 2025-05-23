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
        self.in_layer = nn.Linear(in_channel, H)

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
        # x = batch_size, grid_size_x, grid_size_y, in_channel
        # input layer + nonlinearity
        ax = x[...,1]
        # ax = batch_size, grid_size_x, grid_size_y -> has grid values
        # print(x)
        x = self.in_layer(x)
        # x = batch_size, grid_size_x, grid_size_y, H
        # hidden layers + nonlinearity
        for layer in self.hidden:
            x = torch.sin(2 * np.pi * layer(x))
        # output layer
        output_linear = self.out_layer(x)
        # output_linear = batch_size, grid_size_x, grid_size_y, lifting_dim * num_eigenfunc

        singular_functions = output_linear.view(
            output_linear.shape[0],  # batch_size
            output_linear.shape[1],  # grid_size_x
            output_linear.shape[2],  # grid_size_y
            self.lifting_dim,
            self.num_eigenfunc)      # → (b, n, m, d, l)
        
        singular_functions = singular_functions.permute(0, 3, 4, 1, 2) # → (b, d, l, n, m)
        

        # We tack on a Gaussian in the a(x) direction to ensure
        # that the integral over the domain converges
        ax_tens = torch.einsum('bnm,bdlnm->bdlnm', ax, torch.ones_like(singular_functions))
        singular_functions = singular_functions * torch.exp( - torch.square((ax_tens-self.mu)/self.sigma))
        # singular_functions = (b=batch_size, d=lifting_dim, l=num_eigenfunc, n=grid_size_x, m=grid_size_y)
        return singular_functions, torch.abs(self.sigma), self.mu

def compute_gram_matrix_2d(phi, x_grid, y_grid):
    """
    phi: Tensor of shape (b, d, l, n, m)
    x_grid: Tensor of shape (n,) — x-axis grid
    y_grid: Tensor of shape (m,) — y-axis grid
    Returns: Gram matrix of shape (b, l, l)
    """
    # Step 1: Compute inner product over channels and spatial dimensions: (d, n, m)
    phi_inner = torch.einsum('bdlnm,bdtnm->bltnm', phi, phi)  # shape: (b, l, l, n, m)

    # Step 2: Integrate over x and y using trapz
    # First integrate over y (axis=-1), then x (axis=-2)
    phi_integrated_y = torch.trapz(phi_inner, y_grid, dim=-1)    # shape: (b, l, l, n)
    gram_matrix = torch.trapz(phi_integrated_y, x_grid, dim=-1)  # shape: (b, l, l)

    return gram_matrix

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
        self.singular_vals = Parameter(torch.randn(num_eigenfunc, num_eigenfunc))
        # self.mp.requires_grad = True

    def forward(self, v_t, phi, psi, x_grid, y_grid):
        """
        batch_size = b, num_eigenfunc = l, lifting_dim = d, grid_size_x = n, grid_size_y = m
        v_t: (b, d, n, m)
        phi: (b, l, d, n, m)
        psi: (b, d, l, n, m)
        x_grid: (n,)
        y_grid: (m,)
        """

        # Step 1: Compute the integrand: inner product over d
        # Result: (b, l, n, m)
        integrand = torch.einsum('bldnm,bdnm->blnm', phi, v_t)

        # Step 2: Integrate over y (dim=-1), then x (dim=-1 after y is reduced)
        # Result: (b, l)
        integral_y = torch.trapz(integrand, y_grid, dim=-1)      # shape: (b, l, n)
        integral = torch.trapz(integral_y, x_grid, dim=-1)       # shape: (b, l)

        # Step 3: Multiply with singular values: (l, t) @ (b, l)ᵗ → (b, m)
        # Result: (b, l)
        intermedidiate = torch.einsum('lt,bt->bl', self.singular_vals, integral)

        # Step 4: Project back using ψ: (b, d, l, n, m) × (b, l) → (b, d, n, m)
        mercer_kernel = torch.einsum('bdlnm,bl->bdnm', psi, intermedidiate)

        # Step 5: Add linear transformation of v_t and apply GELU nonlinearity
        output = F.gelu(self.w_lin(v_t.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) + mercer_kernel)

        return output

"""The full model"""
class MNO_Net_Gramm_2D(nn.Module):
    def __init__(self, in_channel, num_eigenfunc, H, N_H, lifting_dim, grid_range, grid_size, kernel_layers=4):
        super(MNO_Net_Gramm_2D, self).__init__()
        """
        MNO network generalized to 2D input grids
        """
        self.grid_range = grid_range  # assume square domain [0, grid_range]^2
        self.n, self.m = grid_size if isinstance(grid_size, tuple) else (grid_size, grid_size)
        self.full_x_grid = torch.linspace(0, grid_range, self.n).to(device)
        self.full_y_grid = torch.linspace(0, grid_range, self.m).to(device)

        self.kernel_layers = kernel_layers

        # 2D MLPs for eigenfunction construction
        self.MNO_MLP_phi = MLP(in_channel, lifting_dim, num_eigenfunc, H, N_H)
        self.MNO_MLP_psi = MLP(in_channel, lifting_dim, num_eigenfunc, H, N_H)

        # Kernel operator
        self.MNO_KO = kernel_operator(lifting_dim, num_eigenfunc)

        # Input lift: now takes 3D input (a(x,y), x, y)
        self.lift = nn.Linear(in_channel, lifting_dim)

        # Output projection
        self.fc1 = nn.Linear(lifting_dim, 2 * lifting_dim)
        self.fc2 = nn.Linear(2 * lifting_dim, 1)


    def forward(self, a):
        # a: (b, n, m, 1)
        grid = self.get_grid(a.shape, a.device)  # (b, n, m, 2)
        z = torch.cat((a, grid), dim=-1)         # (b, n, m, in_channel)

        # Lift to latent space
        v = self.lift(z).permute(0, 3, 1, 2)     # (b, d, n, m)

        # Construct left eigenfunctions (phi)
        phi_t, sigma_phi, mu_phi = self.MNO_MLP_phi(z)  # (b, d, l, n, m)
        gramm_phi = compute_gram_matrix_2d(phi_t, self.full_x_grid, self.full_y_grid)
        phi = phi_t.permute(0, 2, 1, 3, 4)  # (b, l, d, n, m)

        # Construct right eigenfunctions (psi)
        psi, sigma_psi, mu_psi = self.MNO_MLP_psi(z)     # (b, d, l, n, m)
        gramm_psi = compute_gram_matrix_2d(psi, self.full_x_grid, self.full_y_grid)

        # Repeated kernel operator layers
        for _ in range(self.kernel_layers):
            v = self.MNO_KO(v, phi, psi, self.full_x_grid, self.full_y_grid)

        # Final projection
        v = v.permute(0, 2, 3, 1)  # (b, n, m, d)
        v = F.softplus(self.fc1(v))
        output = self.fc2(v)      # (b, n, m, 1)

        return output, gramm_phi, gramm_psi

    def get_grid(self, shape, device): 
        # The grid of the solution
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        gridx = torch.tensor(np.linspace(0, 3, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(0, 3, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).to(device)

""" Read data """
def read_burgers_data(data_path, ntrain, ntest, sub, batch_size):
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

def read_AC_data(data_path, ntrain, ntest, r, s, batch_size):
    reader = MatReader(data_path)
    x_train = reader.read_field('coeff')[:ntrain,::r,::r][:,:s,:s]
    """
        reader.read_field('coeff') = 1500, 129, 129
        reader.read_field('coeff')[:ntrain,::r,::r] = ntrain=1400, 43, 43
        reader.read_field('coeff')[:ntrain,::r,::r][:,:s,:s] = 1400, 43, 43
        x_train = 1400, 43, 43
    """
    y_train = reader.read_field('sol')[:ntrain,::r,::r][:,:s,:s]
    """
        reader.read_field('sol') = 1500, 129, 129
        reader.read_field('sol')[:ntrain,::r,::r] = 1400, 43, 43
        y_train = reader.read_field('sol')[:ntrain,::r,::r][:,:s,:s] = 1400, 43, 43
    
    """
    x_test = reader.read_field('coeff')[-ntest:,::r,::r][:,:s,:s]
    y_test = reader.read_field('sol')[-ntest:,::r,::r][:,:s,:s]
    """
        x_test = 100, 43, 43
        y_test = 100, 43, 43
    """
    x_normalizer = UnitGaussianNormalizer(x_train)
    x_train = x_normalizer.encode(x_train)
    x_test = x_normalizer.encode(x_test)

    y_normalizer = UnitGaussianNormalizer(y_train)
    y_train = y_normalizer.encode(y_train)

    x_train = x_train.reshape(ntrain,s,s,1)
    x_test = x_test.reshape(ntest,s,s,1)
    """ 
        x_train = 1400, 43, 43, 1
        x_test = 100, 43, 43, 1
    """
    train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)
    return x_test, y_test, train_loader, test_loader, y_normalizer
        

def train_and_test(model, x_test, y_test, train_loader, test_loader, 
                   ntrain, ntest, epochs, batch_size,
                   learning_rate, step_size, gamma, s,
                   y_normalizer,
                   plot=False, save_model=False):
    
    """ Training and testing """
    # optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-6)    
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma, verbose=False)

    myloss = LpLoss(size_average=False)
    y_normalizer.cuda()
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
            """
            x = batch, 43, 43, 1, y = batch, 43, 43
            """
            optimizer.zero_grad()
            out, gramm_phi, gramm_psi = model(x)
            out = out.reshape(batch_size, s, s)
            """ out = batch, 43, 43 """
            
            out = y_normalizer.decode(out)
            y = y_normalizer.decode(y)
        
            mse = F.mse_loss(out.view(batch_size, -1), y.view(batch_size, -1))
            l2 = myloss(out.view(batch_size, -1), y.view(batch_size, -1))
            # l2.backward() # l2 relative loss
                        
            uni = torch.eye(gramm_phi.size()[2]).to(device)
            # gramm_phi = b, d, grid_len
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
                
                uni = torch.eye(gramm_phi.size()[2]).to(device)
                orn_phi = torch.mean(((gramm_phi.to(device) - uni).flatten())**2)
                orn_psi = torch.mean(((gramm_psi.to(device) - uni).flatten())**2)
                orn_s = 0 # orn_phi + orn_psi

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

            
            uni = torch.eye(gramm_phi.size()[0]).to(device)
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

""" Model configurations """
data_path = '/home/noam.koren/multiTS/PDE/data/Allen_cahn_2d_128_128_T10.mat'
ntrain = 1400
ntest = 100

batch_size = 20
learning_rate = 0.001

epochs = 500
step_size = 25   # weight-decay step size
gamma = 0.75      # weight-decay rate

num_eigenfunc = 5       
H = 32           # hidden layer dimensionality
N_H = 2          # number of hidden layers
lifting_dim = 32 # the latent dimensionality

grid_range = 1
in_channel = 3   # (a(x), x) for this case

r = 3
grid_size = int(((129 - 1)/r) + 1)
s = grid_size

iterations = epochs*(ntrain//batch_size)

x_test, y_test, train_loader, test_loader, y_normalizer = read_AC_data(
    data_path, ntrain, ntest, r, s, batch_size)
# for learning_rate in [0.001, 0.01, 0.0001]:
for num_eigenfunc in range(7, 8):
    for H in [16, 32, 64, 128, 256]:
        for N_H in range(2, 8):
            for lifting_dim in [16, 32, 64, 128, 256]:
                model = MNO_Net_Gramm_2D(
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
                    s=s,
                    y_normalizer=y_normalizer,
                    )

                with open("/home/noam.koren/multiTS/PDE/neural_operator/Mercer-Neural-Operator-master/ac_results.txt", "a") as log_file:
                    log_file.write(
                        f"SVD Parameters: \
                        num_eigenfunc={num_eigenfunc}, H={H}, N_H={N_H}, lifting_dim={lifting_dim}, learning_rate={learning_rate}\n\
                        Mean Error: {100*torch.mean(test_e).numpy()}, \
                        ORN Error: {100*torch.mean(test_orn).numpy()}\n")
                    log_file.flush()

                torch.cuda.empty_cache()