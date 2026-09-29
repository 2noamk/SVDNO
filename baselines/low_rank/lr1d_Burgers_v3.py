import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from neural_operator.svd_op.results.utils import *
from timeit import default_timer

torch.manual_seed(0)
np.random.seed(0)
device = ('cuda' if torch.cuda.is_available() else 'cpu')


class SimpleMLP(nn.Module):
    """
    A small MLP that can output d*K scalars given an input dimension.
    For example, we can interpret that as (d, K) after reshaping.
    """
    def __init__(self, in_dim, hidden_dim, out_dim, n_layers=2):
        super().__init__()
        layers = []
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(n_layers-1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class LowRankKernelLayer(nn.Module):
    """
    One kernel layer using a low-rank decomposition:
        y_i(x_n) = s_i(x_n)^T * \sum_{j=1}^d [ \sum_{m=1}^N u_j(x_m)*v_j(x_m)*Delta_x ]
    """
    def __init__(self, d, K, dx=1.0):
        """
        d: dimension of the vector function v
        K: rank of the kernel
        dx: if you need a "delta_x" factor for approximate integration
        """
        super().__init__()
        self.d = d
        self.K = K
        self.dx = dx  # For numerical integration scaling
    
    def forward(self, v_t, s, u):
        """
        v: (batch, d, N)  -> the function values v_j(x_m)
        s: (batch, N, d, K) -> s_i(z(x_n)) in R^K, for i=1..d
        u: (batch, N, d, K) -> u_j(z(x_m)) in R^K, for j=1..d

        We assume s, u have already been computed from an MLP and reshaped to match (d,K).
        """
        B, d, N = v_t.shape
        ## First calculate inner product of v_t and ו
        # construct integrand-tensor  
        # v_t = (batch_size = n, lifting_dim = i, grid_size = j), 
        # u = (batch_size = n, num_eigenfunc = k, grid_size = j)
        # integrand = (batch_size = n, lifting_dim = i, num_eigenfunc = k, grid_size = j)
        # multiply for fixed n, j: v_t[n,:,j] with dim i, phi[n,:,j] with dim k, 
        # outer pro
        # duct: v_t[n,:,j]* phi[n,:,j] - has dim: i*k
        integrand = torch.einsum('nij,nkj->nikj', v_t, u)
        
        integration_domain = torch.einsum('nj,nikj->nikj', domain, torch.ones_like(integrand))

        # integral[latent_dimension_idx, eigenfunction_idx]
        # performs integration using the trapezoidal rule along the grid dim, dim 3, j, (start at dim 0).
        # integral = (batch_size = n, lifting_dim = i, num_eigenfunc = k)
        integral = torch.trapz(integrand, integration_domain, dim=3)
        
        #sum on i: so integral will be n,k and put the result in U 
        U = integral.sum(dim=1)  # shape: (n, k)

        
        # s is n,k multiply: s*U^T
        output = torch.matmul(s, U.transpose(0, 1))  # (n, k) @ (k, n) → (n, n)

        
        mercer_kernel = torch.einsum('nlx,nik->nix', s, integral)

        # multiply u_jk(x_m)*v_j(x_m) for each m, j, k
        # shape after multiplication: (B, N, d, K)
        u_times_v = u[..., :] * v_perm.unsqueeze(-1)  # broadcasting v along last dimension
        # sum over m => dimension 1, so we get (B, d, K) after sum
        # but be mindful that the dimension order is currently (B, N, d, K).
        # So we want sum over N=1 => index 1
        U_ = torch.sum(u_times_v, dim=1) * self.dx  # shape (B, d, K)

        # 2) Sum over j to get "global" (K)-vector for each batch
        #    We want: sum_j U_{j,k}, giving us a single (K)-vector for each batch
        #    But note that U_ is (B, d, K), so sum over j => dimension 1
        #    -> shape: (B, K)
        U_agg = torch.sum(U_, dim=1)  # shape (B, K)

        # 3) Now for each x_n, i => y_i(x_n) = s_i(x_n)^T * U_agg
        #    s_i(x_n) is shape (B, N, d, K), for each i => dimension 2 is i
        #    We want to broadcast U_agg (B,K) to multiply each s_i(x_n) in dimension K
        #    Then sum over K => scalar per (i,x_n).
        # We'll do it vectorized:
        #   out_i(x_n) = sum_k s_i(x_n,k) * U_agg(k)
        # dimensionally => (B, N, d, K) * (B, K) -> (B, N, d)
        # We'll first expand U_agg to (B, 1, 1, K):
        U_agg_expand = U_agg.view(B, 1, 1, self.K)  # shape (B,1,1,K)
        y = torch.sum(s * U_agg_expand, dim=-1)  # sum over K => shape (B, N, d)

        # Permute y to match (B, d, N) if needed
        y = y.permute(0, 2, 1)  # => (B, d, N)
        # That is our integral operator result.

        return y

    def forward(self, v, s, u):
        """
        v: (batch, d, N)  -> the function values v_j(x_m)
        s: (batch, N, d, K) -> s_i(z(x_n)) in R^K, for i=1..d
        u: (batch, N, d, K) -> u_j(z(x_m)) in R^K, for j=1..d

        We assume s, u have already been computed from an MLP and reshaped to match (d,K).
        """
        B, d, N = v.shape
        # s has shape (B, N, d, K)
        # u has shape (B, N, d, K)

        # 1) Compute "integrals" for each j,k:
        #      U_{j,k} = sum_{m=1}^N [ u_{j,k}(x_m) * v_j(x_m) ] * dx
        # We'll do this in batch form:
        #  - u is (B, N, d, K)
        #  - v is (B, d, N), so we can broadcast properly
        #  We'll reorder v to (B, N, d) to align with indexing
        v_perm = v.permute(0, 2, 1)  # now shape = (B, N, d)

        # multiply u_jk(x_m)*v_j(x_m) for each m, j, k
        # shape after multiplication: (B, N, d, K)
        u_times_v = u[..., :] * v_perm.unsqueeze(-1)  # broadcasting v along last dimension
        # sum over m => dimension 1, so we get (B, d, K) after sum
        # but be mindful that the dimension order is currently (B, N, d, K).
        # So we want sum over N=1 => index 1
        U_ = torch.sum(u_times_v, dim=1) * self.dx  # shape (B, d, K)

        # 2) Sum over j to get "global" (K)-vector for each batch
        #    We want: sum_j U_{j,k}, giving us a single (K)-vector for each batch
        #    But note that U_ is (B, d, K), so sum over j => dimension 1
        #    -> shape: (B, K)
        U_agg = torch.sum(U_, dim=1)  # shape (B, K)

        # 3) Now for each x_n, i => y_i(x_n) = s_i(x_n)^T * U_agg
        #    s_i(x_n) is shape (B, N, d, K), for each i => dimension 2 is i
        #    We want to broadcast U_agg (B,K) to multiply each s_i(x_n) in dimension K
        #    Then sum over K => scalar per (i,x_n).
        # We'll do it vectorized:
        #   out_i(x_n) = sum_k s_i(x_n,k) * U_agg(k)
        # dimensionally => (B, N, d, K) * (B, K) -> (B, N, d)
        # We'll first expand U_agg to (B, 1, 1, K):
        U_agg_expand = U_agg.view(B, 1, 1, self.K)  # shape (B,1,1,K)
        y = torch.sum(s * U_agg_expand, dim=-1)  # sum over K => shape (B, N, d)

        # Permute y to match (B, d, N) if needed
        y = y.permute(0, 2, 1)  # => (B, d, N)
        # That is our integral operator result.

        return y

class LowRankKernelModel(nn.Module):
    def __init__(
        self, 
        grid_size,
        d=4,         # dimension of v
        K=8,         # rank
        in_dim=2,    # input dimension to MLP (e.g. x, a(x))
        hidden_dim=32,
        n_layers=2,
        n_kernel_layers=4,
        grid_range=1.0,
        # dx=None
    ):
        """
        d: dimension of the vector function v
        K: rank of low-rank kernel
        in_dim: dimension of inputs to s_MLP, u_MLP (z = (a(x), x))
        hidden_dim, n_layers: MLP architecture details
        n_kernel_layers: how many times we apply the integral operator
        grid_range: maximum x for domain [0, grid_range]
        # dx: if None, we compute dx=grid_range/N on the fly
        """
        super().__init__()

        self.d = d
        self.K = K
        self.n_kernel_layers = n_kernel_layers
        self.grid_range = grid_range
        dx_val = self.grid_range / float(grid_size)

        # Two MLPs: one for s, one for u
        # Each outputs d*K scalars, which we reshape to (d, K).
        self.s_mlp = SimpleMLP(
            in_dim, hidden_dim, out_dim=d*K, n_layers=n_layers
        )
        self.u_mlp = SimpleMLP(
            in_dim, hidden_dim, out_dim=d*K, n_layers=n_layers
        )

        # We create a sequence of kernel layers
        kernel_list = []
        for _ in range(n_kernel_layers):
            kernel_list.append(LowRankKernelLayer(d, K, dx=dx_val)) 
            # We'll multiply by dx ourselves in forward if needed
        self.kernel_layers = nn.ModuleList(kernel_list)

        # Optional linear transformations: 
        #   e.g., input lift from 1 -> d
        #   or final projection from d -> 1
        self.lift = nn.Linear(2, d)
        self.projection = nn.Linear(d, 1)

    def get_grid(self, batch_size, n_points, device):
        """
        Create a 1D grid from 0..grid_range with n_points.
        Returns shape (batch_size, n_points, 1).
        """
        gridx = torch.linspace(0, self.grid_range, n_points, device=device)
        gridx = gridx.unsqueeze(-1).expand(batch_size, n_points, 1)
        return gridx

    def forward(self, a):
        """
        a: (batch, N, 1)  -> the function a(x) on N points.
           We'll also incorporate x in 'z = [a(x), x]'.
        Returns: (batch, N, 1) final predicted function.
        """
        B, N, _ = a.shape
        device = a.device

        # Build coordinate grid
        x_grid = self.get_grid(B, N, device)
        # z = [a, x], shape (B, N, 2)
        z = torch.cat([a, x_grid], dim=-1)

        # Lift the input to dimension d
        # shape -> (B, N, d)
        v = self.lift(z).to(device)  # a is (B,N,1), output -> (B,N,d)

        # Permute to (B, d, N) to keep consistent
        v = v.permute(0, 2, 1)

        # If dx not specified, compute dx from grid_range / N
        dx_val = self.grid_range / float(N)

        # For each kernel layer:
        for layer in self.kernel_layers:
            # 1) Compute s, u from MLPs
            # s_mlp, u_mlp produce (B*N, d*K), so we reshape 
            z_reshaped = z.view(B*N, -1)    # (B*N, in_dim)
            s_out = self.s_mlp(z_reshaped)  # (B*N, d*K)
            u_out = self.u_mlp(z_reshaped)  # (B*N, d*K)

            # reshape to (B, N, d, K)
            s_out = s_out.view(B, N, self.d, self.K)
            u_out = u_out.view(B, N, self.d, self.K)

            # 2) Apply the kernel operator
            #    y = v + integral_part
            #    If you want a "residual" style update, do v = v + layer(...)
            #    or if you want only integral output, do v = layer(...)
            v = layer(v, s_out, u_out)
            # Let’s do a residual update (typical in many operator networks):
            # v = v + integral_part

        # v is now (B, d, N).  Project each point from d -> 1 dimension
        v = v.permute(0, 2, 1)  # (B, N, d)
        out = self.projection(v)  # (B, N, 1)

        return out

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
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            out = model(x)

            mse = F.mse_loss(out.view(batch_size, -1), y.view(batch_size, -1))
            l2 = myloss(out.view(batch_size, -1), y.view(batch_size, -1))
            l2.backward() # l2 relative loss
                                    

            optimizer.step()
            train_mse += mse.item()
            train_l2 += l2.item()
         
        scheduler.step() # !!!  
        
        model.eval()
        test_l2 = 0.0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)

                out = model(x)
                test_l2 += myloss(out.view(batch_size, -1), y.view(batch_size, -1)).item()
               

        train_mse /= len(train_loader)
        train_l2 /= ntrain
        test_l2 /= ntest
        
        train_loss[ep] = train_l2
        test_loss[ep] = test_l2

        t2 = default_timer()
        print('Epoch-{}, Time-{:0.4f}, Train-MSE-{:0.4f}, Train-L2-{:0.4f}, Test-L2-{:0.4f}'
            .format(ep, t2-t1, train_mse, train_l2, test_l2))
        
    """ Prediction """
    pred = []
    test_e = []
    test_mse = []
    batch_size = 1
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=1, shuffle=False)
    with torch.no_grad():
        
        index = 0
        for x, y in test_loader:
            test_l2 = 0 
            x, y = x.to(device), y.to(device)

            out = model(x)
            test_l2 = myloss(out.view(batch_size, -1), y.view(batch_size, -1)).item()
            mse = torch.mean(torch.square(out.view(batch_size, -1) -y.view(batch_size, -1)))

            
            test_e.append(test_l2)
            test_mse.append( mse )
            pred.append(out)
            print("Batch-{}, Test-loss-{:0.6f}".format(index, test_l2))
            index += 1

    pred = torch.cat((pred))
    test_e = torch.tensor((test_e))   
    test_mse = torch.tensor((test_mse))
    print('Mean Error:', 100*torch.mean(test_e).numpy())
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


    return test_e

""" Model configurations """
data_path = '/home/noam.koren/multiTS/PDE/data/burgers_data_R10.mat'
ntrain = 1000
ntest = 100

batch_size = 20
learning_rate = 0.001

epochs = 500
step_size = 100   # weight-decay step size
gamma = 0.5      # weight-decay rate

k = 4       
H = 32           # hidden layer dimensionality
N_H = 2          # number of hidden layers
lifting_dim = 32 # the latent dimensionality

sub = 2**3       # subsampling rate
grid_size = 2**13 // sub # total grid size divided by the subsampling rate
grid_range = 1
in_channel = 2   # (a(x), x) for this case

iterations = epochs*(ntrain//batch_size)

x_test, y_test, train_loader, test_loader = read_data(data_path, ntrain, ntest, sub, batch_size)

N=1
model = LowRankKernelModel(
    grid_size=N,
    d=4,
    K=8,
    in_dim=2,      # (a, x)
    hidden_dim=32,
    n_layers=2,
    n_kernel_layers=4,
    grid_range=1.0
).to(device)

test_e = train_and_test(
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

with open("/home/noam.koren/multiTS/PDE/neural_operator/Mercer-Neural-Operator-master/training_lr_log.txt", "a") as log_file:
    log_file.write(
        f"lr Parameters: \
        K={k}, H={H}, N_H={N_H}, lifting_dim={lifting_dim}, learning_rate={learning_rate}\n\
        Mean Error: {100*torch.mean(test_e).numpy()}\n")
    log_file.flush()
