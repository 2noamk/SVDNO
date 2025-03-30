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
        """x = batch=20, 43, 43, 3"""
        # input layer + nonlinearity
        ax = x[...,1]
        """x = 20, 43, 43"""
        # print(x)
        x = self.in_layer(x)
        """x = 20, 43, 43, lift"""
        # hidden layers + nonlinearity
        for layer in self.hidden:
            x = torch.sin(2 * np.pi * layer(x))
        # output layer
        output_linear = self.out_layer(x)
        """x = 20, 43, 43, num_eig"""
        # We tack on a Gaussian in the a(x) direction to ensure
        # that the integral over the domain converges
        ax_tens = torch.einsum('...j,...ji->...ji', ax, torch.ones_like(output_linear))
        """ax_tens = 20, 43, 43, num_eig"""
        output = output_linear * torch.exp( - torch.square((ax_tens-self.mu)/self.sigma))
        """output = 20, 43, 43, num_eig"""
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

    def forward(self, v_t, phi, psi, domain):
        "Feedforward, nonlinearity is ReLU"
        """ 
            v_t = batch, lift_dim, 43, 43
            phi = batch, num_eig, 43, 43
            psi = batch, num_eig, 43, 43 
            domain = batch_size, x_grid_size=43, y_grid_size=43
        """
        ## First calculate q vector
        # construct integrand
        q_integrand         = torch.einsum('nlxy,njxy->nljxy', phi, v_t).to(device)
        """ q_integrand = batch, num_eig, lift_dim, 43, 43 """
        # do x integral
        x_dom               = domain[0,:,0].to(device)
        x_integrand         = torch.einsum('x, nljxy->nljxy', x_dom, torch.ones_like(q_integrand))
        """ x_integrand = batch, num_eig, lift_dim, grid_x=43, grid_y=43 """
        integral_x          = torch.trapz(q_integrand, x_integrand,     dim=3)
        """ x_integrand = batch, num_eig, lift_dim, grid_y=43 """
        # do y integral
        y_dom               = domain[0,0,:].to(device) # how do i know if 0 or 1 in dim 1?
        y_integrand         = torch.einsum('y,nljy->nljy', y_dom, torch.ones_like(integral_x))
        """ y_integrand = batch, num_eig, lift_dim, grid_y=43 """
        q                   = torch.trapz(integral_x, y_integrand,      dim=3)
        """ q = batch, num_eig, lift_dim """

        ## Now calculate the kernel via mercer
        #  transform with mercer parameters
        mercer_kernel   = torch.einsum('nlxy,lij,nlj->nixy', psi, self.mp, q)
        """ mercer_kernel = batch, lift_dim, 43, 43 """
        # Do final non-linearity to find full kernel operation
        output = F.relu(self.w_lin((v_t + mercer_kernel).permute(0,2,3,1))).permute(0,3,1,2)
        """ output = batch, lift_dim, 43, 43 """
        return output

class gramm_matrix(nn.Module):
    def __init__(self, in_channel, num_eigenfunc, H, N_H):
        """
        Returns the Gramm matrix
        """
        super(gramm_matrix, self).__init__()

        self.MNO_MLP = MLP(in_channel, num_eigenfunc, H, N_H)
    
    def forward(self, mesh_res, ax_res, n_sigma, sigma, mu):
    #     "Feed-forward. No non-linearities or learning parameters here"
        # construct domain
        x_dom   = torch.linspace(0, 1, steps=mesh_res).to(device)
        y_dom   = torch.linspace(0, 1, steps=mesh_res).to(device)
        ax_dom  = torch.linspace(mu - n_sigma*sigma, mu + n_sigma*sigma, steps=n_sigma*ax_res).to(device)
        """x_dom = mesh_res, y_don = mesh_res, ax_dom = n_sigma*ax_res (vectors)"""        
        grid_x, grid_y, grid_ax = torch.meshgrid(x_dom, y_dom, ax_dom)
        grid_full       = torch.stack((grid_x, grid_y, grid_ax), dim=-1)
        """
            grid_x = mesh_res, mesh_res, n_sigma*ax_res, grid_y = mesh_res, mesh_res, n_sigma*ax_res, 
            grid_ax = mesh_res, mesh_res, n_sigma*ax_res, grid_full = mesh_res, mesh_res, n_sigma*ax_res, 3
        """        
        # construct eigenfunctions
        eigs, _, _      = self.MNO_MLP(grid_full)
        """ eigs = mesh_res, mesh_res, n_sigma*ax_res, num_eigs """
        eigs_product    = torch.einsum('xyal, xyam->xyalm', eigs, eigs)
        """ eigs = mesh_res, mesh_res, n_sigma*ax_res, num_eigs, num_eigs """
        # construct domain and do first integral over x
        x_int          = torch.einsum('x, xyalm->xyalm', x_dom, torch.ones_like(eigs_product))
        integral_x     = torch.trapz(eigs_product, x_int, dim=0)
        """ integral_x = mesh_res, n_sigma*ax_res, num_eigs, num_eigs """
        # second integral over y
        y_int          = torch.einsum('y, yalm->yalm', y_dom, torch.ones_like(integral_x))
        integral_xy    = torch.trapz(integral_x, y_int, dim=0)
        """ integral_xy = n_sigma*ax_res, num_eigs, num_eigs """
        # third integral over t
        # t_int          = torch.einsum('t,talm->talm', t_dom, torch.ones_like(integral_xy))
        # integral_xyt   = torch.trapz(integral_xy, t_int, dim=0)
        # calculate final integral over a(x)
        a_int          = torch.einsum('a,alm->alm', ax_dom, torch.ones_like(integral_xy))
        gramm_matrix   = torch.trapz(integral_xy, a_int, dim=0)
        """ gramm_matrix = num_eigs, num_eigs """
        return gramm_matrix

"""The full model"""
class MNO_Net_Gramm(nn.Module):
    def __init__(self, in_channel, num_eigenfunc, H, N_H, lifting_dim, grid_range=1, kernel_layers=4):
        super(MNO_Net_Gramm, self).__init__()
        """
        The total network. We've hardcoded 4 kernel layers here
        """

        self.grid_range = grid_range 
        self.kernel_layers = kernel_layers
        # The MLP
        self.MNO_MLP_phi = MLP(in_channel, num_eigenfunc, H, N_H)
        self.MNO_MLP_psi = MLP(in_channel, num_eigenfunc, H, N_H)

        # The kernel operator
        self.MNO_KO  = kernel_operator(lifting_dim, num_eigenfunc)

        # The gramm matrix generator
        self.MNO_GRM = gramm_matrix(in_channel, num_eigenfunc, H, N_H)

        # The input lift
        self.lift = nn.Linear(3, lifting_dim) # input channel is 2: (x, y, a(x,y))

        # The output projection
        self.fc1 = nn.Linear(lifting_dim, 2*lifting_dim)
        self.fc2 = nn.Linear(2*lifting_dim, 1)

    # def forward(self, a, x_res=100, ax_res=100, n_sigma=2):
    def forward(self, a, mesh_res=20, ax_res=20, n_sigma=2):
        """ x = batch_size, 43, 43 """
        grid = self.get_grid(a.shape, a.device)
        """ grid = batch_size, 43, 43, 2 """
        z = torch.cat((a, grid), dim=-1)
        """ z = batch_size, 43, 43, 3 """
        
        domain = z[...,0]
        """ domain = batch_size, x_grid_size=43, y_grid_size=43"""
        v = torch.einsum('...kij->...jki', self.lift(z))
        """ v = batch_size, lifting_dim, 43, 43 """
      
    
        # constructing the eigenfunctions
        phi_t, sigma_phi, mu_phi  = (self.MNO_MLP_phi(z))
        """ phi_t = batch_size, 43, 43, num_eigenfunc """
        
        phi = torch.einsum('...kij->...jki', phi_t)
        """ phi_t = batch_size, num_eigenfunc, 43, 43 """
        
        # constructing the eigenfunctions
        psi_t, sigma_psi, mu_psi  = (self.MNO_MLP_psi(z))
        """ psi_t = batch_size, 43, 43, num_eigenfunc """
        psi = torch.einsum('...kij->...jki', psi_t)
        """ psi_t = batch_size, num_eigenfunc, 43, 43 """
        
        # construct the gramm matrix
        gramm_phi = self.MNO_GRM(mesh_res, ax_res, n_sigma, sigma_phi.item(), mu_phi.item())
        # gramm = num_eigenfunc, num_eigenfunc
        
        # construct the gramm matrix
        gramm_psi = self.MNO_GRM(mesh_res, ax_res, n_sigma, sigma_psi.item(), mu_psi.item())
        # gramm = num_eigenfunc, num_eigenfunc
        
        for _ in range(self.kernel_layers):
            v = self.MNO_KO(v, phi, psi, domain=domain)
        """ v = batch_size, lifting_dim, 43, 43 """
        # permute for final projections
        v = v.permute(0,2,3,1)
        # final projecting function
        v = self.fc1(v)
        """ v = batch_size, 43, 43, lifting_dim """
        v = F.softplus(v)
        """ v = batch_size, 43, 43, 2*lifting_dim """
        output = self.fc2(v)
        """ output = batch_size, 43, 43, 1"""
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
                        
            uni = torch.eye(gramm_phi.size()[0]).to(device)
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
                
                uni = torch.eye(gramm_phi.size()[0]).to(device)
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
h = int(((129 - 1)/r) + 1)
s = h

iterations = epochs*(ntrain//batch_size)

x_test, y_test, train_loader, test_loader, y_normalizer = read_AC_data(
    data_path, ntrain, ntest, r, s, batch_size)
# for learning_rate in [0.001, 0.01, 0.0001]:
for num_eigenfunc in range(2, 3):
    for H in [16, 32, 64, 128, 256]:
        for N_H in range(2, 8):
            for lifting_dim in [16, 32, 64, 128, 256]:
                model = MNO_Net_Gramm(
                    in_channel=in_channel,
                    num_eigenfunc=num_eigenfunc, 
                    H=H, 
                    N_H=N_H, 
                    lifting_dim=lifting_dim,
                    grid_range=grid_range,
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