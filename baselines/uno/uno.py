# coding=utf-8
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.utils.data import TensorDataset, DataLoader, Dataset
import numpy as np
import os
import sys
import h5py

from timeit import default_timer

sys.path.append('/u/noamkoren/SVDNO/')
from utils import LpLoss



def compute_gram_matrix_1d(phi, x_grid):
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

class MLP1D(nn.Module):
    def __init__(self, 
                 in_channel, 
                 lifting_dim, 
                 num_eigenfunc, 
                 H,
                 N_H):
        """
        The MLP generating the eigenfunctions. Has several hyperparameters:
        in_channel    - input dimensionality
        num_eigenfunc   - output dimensionality (i.e. number of eigenfunctions)
        H       - hidden layer dimensionality
        N_H     - number of hidden layers
        """
        super(MLP1D, self).__init__()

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

"""The kernel operator class, maps v_{t} to v_{t+1}"""
class KernelOperator1D(nn.Module):
    def __init__(self, lifting_dim, num_eigenfunc):
        """
        The kernel operator. Maps v_{t} to v_{t+1}.
        Has hyperparameters
        lifting_dim  - the latent dimensionality
        num_eigenfunc   - the number of eigenfunctions
        """
        super(KernelOperator1D, self).__init__()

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
        # output = F.gelu((self.w_lin(v_t.permute(0,2,1))).permute(0,2,1) + mercer_kernel)
        return mercer_kernel
        # return output

class SpectralConv1d_Uno(nn.Module):
    def __init__(self, in_codim, out_codim, dim1,modes1 = None):
        super(SpectralConv1d_Uno, self).__init__()

        """
        1D Fourier layer. It does FFT, linear transform, and Inverse FFT.
        dim1 = Default output grid size along x (or 1st dimension of output domain)
        Ratio of grid size of the input and the output implecitely
        set the expansion or contraction farctor along each dimension of the domain.
        modes1 = Number of fourier modes to consider for the integral operator.
                Number of modes must be compatibale with the input grid size
                and desired output grid size.
                i.e., modes1 <= min( dim1/2, input_dim1/2).
                Here "input_dim1" is the grid size along x axis (or first dimension) of the input domain.
        in_codim = Input co-domian dimension
        out_codim = output co-domain dimension
        """
        in_codim = int(in_codim)
        out_codim = int(out_codim)
        self.in_channels = in_codim
        self.out_channels = out_codim
        self.dim1 = dim1 #output dimensions
        if modes1 is not None:
            self.modes1 = modes1 #Number of Fourier modes to multiply, at most floor(N/2) + 1
        else:
            self.modes1 = dim1//2

        self.scale = (1 / (2*in_codim))**(1.0/2.0)
        self.weights1 = nn.Parameter(self.scale * torch.randn(in_codim, out_codim, self.modes1, dtype=torch.cfloat))

    # Complex multiplication
    def compl_mul1d(self, input, weights):
        # (batch, in_channel, x ), (in_channel, out_channel, x) -> (batch, out_channel, x)
        return torch.einsum("bix,iox->box", input, weights)

    def forward(self, x, dim1 = None):
        """
        input shape = (batch, in_codim, input_dim1)
        output shape = (batch, out_codim, dim1)
        """
        if dim1 is not None:
            self.dim1 = dim1
        batchsize = x.shape[0]

        x_ft = torch.fft.rfft(x, norm = 'forward')

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels,  self.dim1//2 + 1 , dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1] = self.compl_mul1d(x_ft[:, :, :self.modes1], self.weights1)

        #Return to physical space
        x = torch.fft.irfft(out_ft, n=self.dim1, norm = 'forward')
        return x

class pointwise_op_1D(nn.Module):
    """
    All variables are consistent with the SpectralConv1d_Uno class.
    """
    def __init__(self, in_codim, out_codim,dim1):
        super(pointwise_op_1D,self).__init__()
        self.conv = nn.Conv1d(int(in_codim), int(out_codim), 1)
        self.dim1 = int(dim1)

    def forward(self,x, dim1 = None):
        if dim1 is None:
            dim1 = self.dim1
        x_out = self.conv(x)

        x_out = torch.nn.functional.interpolate(x_out, size = dim1,mode = 'linear',align_corners=True)
        return x_out

def init_svd_from_pretrained(model):
    """
    Zero-initialise all new SVD parameters and, optionally,
    freeze the pre-trained UNO weights.
    """
    for m in model.modules():
        if isinstance(m, KernelOperator1D):
            nn.init.zeros_(m.singular_vals)        # Σ ← 0
        if isinstance(m, nn.Conv1d) and hasattr(m, 'kernel_to_out'):
            # kernel_to_out lives inside OperatorBlock_1D
            nn.init.zeros_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # ===== (optional) freeze every *old* parameter =========
    # for name, p in model.named_parameters():
    #     if "svd." not in name and "kernel_to_out" not in name:
    #         p.requires_grad_(False)
    # =======================================================

class OperatorBlock_1D(nn.Module):
    """
    Normalize = if true performs InstanceNorm1d on the output.
    Non_Lin = if true, applies point wise nonlinearity.
    All other variables are consistent with the SpectralConv1d_Uno class.
    """
    def __init__(self, in_codim, out_codim,dim1,modes1, Normalize = True,Non_Lin = True):
        super(OperatorBlock_1D,self).__init__()
        self.conv = SpectralConv1d_Uno(in_codim, out_codim, dim1,modes1)
        self.w = pointwise_op_1D(in_codim, out_codim, dim1)
        self.normalize = Normalize
        self.non_lin = Non_Lin
        
        lifting_dim=128
        num_eigenfunc=8
        H=64
        N_H=4
                 
        self.psi = MLP1D(in_channel=in_codim, 
                 lifting_dim=lifting_dim, 
                 num_eigenfunc=num_eigenfunc, 
                 H=H,
                 N_H=N_H)
        self.phi = MLP1D(in_channel=in_codim, 
                 lifting_dim=lifting_dim, 
                 num_eigenfunc=num_eigenfunc, 
                 H=H,
                 N_H=N_H)
        self.svd = KernelOperator1D(lifting_dim=lifting_dim, num_eigenfunc=num_eigenfunc)
        
        
        # project kernel output to out_codim so shapes add up
        self.kernel_to_out = nn.Conv1d(lifting_dim, out_codim, 1)

        
        if Normalize:
            self.normalize_layer = torch.nn.InstanceNorm1d(int(out_codim),affine=True)

    def forward(self,x, dim1 = None):
        """
        input shape = (batch, in_codim, input_dim1)
        output shape = (batch, out_codim, dim1)
        """
        x1_out = self.conv(x,dim1)
        x2_out = self.w(x,dim1)
        
        
        # # (b,c,n) → (b,n,c)
        # x_perm = x.permute(0, 2, 1)
        # phi, _, _ = self.phi(x_perm)
        # psi, _, _ = self.psi(x_perm)

        # # grid (n,)
        # full_x_grid = torch.linspace(0, 1, x.shape[1], device=x.device)

        # gramm_phi = compute_gram_matrix_1d(phi, full_x_grid)
        # gramm_psi = compute_gram_matrix_1d(psi, full_x_grid)

        # v_t = x_perm  # (b,n,c) – adapt if you need lifting first
        # kernel = self.svd(v_t, phi, psi, full_x_grid)           # (b,d,n)
        # x3_out = self.kernel_to_out(kernel.permute(0, 2, 1))    # (b,out_codim,n)

        # x_out = x1_out + x2_out + x3_out
        x_out = x1_out + x2_out 

        
        if self.normalize:
            x_out = self.normalize_layer(x_out)
        if self.non_lin:
            x_out = F.gelu(x_out)
        return x_out

    
    def get_grid(self, shape, device):
            # The grid of the solution
            batchsize, size_x = shape[0], shape[1]
            gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
            gridx = gridx.reshape(1, size_x, 1).repeat([batchsize, 1, 1])
            return gridx.to(device)

class UNO1d(nn.Module):
    def __init__(self, in_channels, out_channels, width, pad = 9, factor = 1, initial_step = 10):
        super(UNO1d, self).__init__()

        self.in_width = in_channels
        self.width = width 
        
        self.padding = pad  # pad the domain if input is non-periodic

        self.fc_n1 = nn.Linear(self.in_width, self.width//2)

        self.fc0 = nn.Linear(self.width//2, self.width) 

        self.conv0 = OperatorBlock_1D(self.width, 2*factor*self.width,24, 11)

        self.conv1 = OperatorBlock_1D(2*factor*self.width, 4*factor*self.width, 12, 5, Normalize = True)

        self.conv2 = OperatorBlock_1D(4*factor*self.width, 4*factor*self.width, 12, 5)

        self.conv4 = OperatorBlock_1D(4*factor*self.width, 2*factor*self.width, 24, 5, Normalize = True)

        self.conv5 = OperatorBlock_1D(4*factor*self.width, self.width, 57, 11) # will be reshaped

        self.fc1 = nn.Linear(2*self.width, 1*self.width)
        self.fc2 = nn.Linear(1*self.width, out_channels)

    def forward(self, x, grid):
        x = torch.cat((x, grid), dim=-1)

        x_fc_1 = self.fc_n1(x)
        x_fc_1 = F.gelu(x_fc_1)

        x_fc0 = self.fc0(x_fc_1)
        x_fc0 = F.gelu(x_fc0)
        
        x_fc0 = x_fc0.permute(0, 2, 1)
        # scale = math.ceil(x_fc0.shape[-1]/43)
        x_fc0 = F.pad(x_fc0, [0,self.padding])
        
        D1 = x_fc0.shape[-1]
        x_c0 = self.conv0(x_fc0,D1//2)

        x_c1 = self.conv1(x_c0,D1//4)

        x_c2 = self.conv2(x_c1,D1//4)
        
        x_c4 = self.conv4(x_c2 ,D1//2)
        x_c4 = torch.cat([x_c4, x_c0], dim=1)

        x_c5 = self.conv5(x_c4,D1)
        x_c5 = torch.cat([x_c5, x_fc0], dim=1)


        if self.padding!=0:
            x_c5 = x_c5[..., :-self.padding]


        x_c5 = x_c5.permute(0, 2, 1)

        x_fc1 = self.fc1(x_c5)
        x_fc1 = F.gelu(x_fc1)

        x_out = self.fc2(x_fc1)
        return x_out.unsqueeze(-2)


class SpectralConv2d_Uno(nn.Module):
    def __init__(self, in_codim, out_codim, dim1, dim2,modes1 = None, modes2 = None):
        super(SpectralConv2d_Uno, self).__init__()

        """
        2D Fourier layer. It does FFT, linear transform, and Inverse FFT.
        dim1 = Default output grid size along x (or 1st dimension of output domain)
        dim2 = Default output grid size along y ( or 2nd dimension of output domain)
        Ratio of grid size of the input and the output implecitely
        set the expansion or contraction farctor along each dimension.
        modes1, modes2 = Number of fourier modes to consider for the ontegral operator
                        Number of modes must be compatibale with the input grid size
                        and desired output grid size.
                        i.e., modes1 <= min( dim1/2, input_dim1/2).
                        Here "input_dim1" is the grid size along x axis (or first dimension) of the input domain.
                        Other modes also the have same constrain.
        in_codim = Input co-domian dimension
        out_codim = output co-domain dimension
        """

        in_codim = int(in_codim)
        out_codim = int(out_codim)
        self.in_channels = in_codim
        self.out_channels = out_codim
        self.dim1 = dim1
        self.dim2 = dim2
        if modes1 is not None:
            self.modes1 = modes1
            self.modes2 = modes2
        else:
            self.modes1 = dim1//2-1
            self.modes2 = dim2//2
        self.scale = (1 / (2*in_codim))**(1.0/2.0)
        self.weights1 = nn.Parameter(self.scale * (torch.randn(in_codim, out_codim, self.modes1, self.modes2, dtype=torch.cfloat)))
        self.weights2 = nn.Parameter(self.scale * (torch.randn(in_codim, out_codim, self.modes1, self.modes2, dtype=torch.cfloat)))

    # Complex multiplication
    def compl_mul2d(self, input, weights):

        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x, dim1 = None,dim2 = None):
        if dim1 is not None:
            self.dim1 = dim1
            self.dim2 = dim2
        batchsize = x.shape[0]
        #Compute Fourier coeffcients up to factor of e^(- something constant)
        x_ft = torch.fft.rfft2(x, norm = 'forward')
        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels,  self.dim1, self.dim2//2 + 1 , dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)

        #Return to physical space
        x = torch.fft.irfft2(out_ft, s=(self.dim1, self.dim2),norm = 'forward')
        return x

class pointwise_op_2D(nn.Module):
    """
    dim1 = Default output grid size along x (or 1st dimension)
    dim2 = Default output grid size along y ( or 2nd dimension)
    in_codim = Input co-domian dimension
    out_codim = output co-domain dimension
    """
    def __init__(self, in_codim, out_codim,dim1, dim2):
        super(pointwise_op_2D,self).__init__()
        self.conv = nn.Conv2d(int(in_codim), int(out_codim), 1)
        self.dim1 = int(dim1)
        self.dim2 = int(dim2)

    def forward(self,x, dim1 = None, dim2 = None):
        """
        input shape = (batch, in_codim, input_dim1,input_dim2)
        output shape = (batch, out_codim, dim1,dim2)
        """
        if dim1 is None:
            dim1 = self.dim1
            dim2 = self.dim2
        x_out = self.conv(x)

        #ft = torch.fft.rfft2(x_out)
        #ft_u = torch.zeros_like(ft)
        #ft_u[:dim1//2-1,:dim2//2-1] = ft[:dim1//2-1,:dim2//2-1]
        #ft_u[-(dim1//2-1):,:dim2//2-1] = ft[-(dim1//2-1):,:dim2//2-1]
        #x_out = torch.fft.irfft2(ft_u)

        x_out = torch.nn.functional.interpolate(x_out, size = (dim1, dim2),mode = 'bicubic',align_corners=True, antialias=True)
        return x_out

class OperatorBlock_2D(nn.Module):
    """
    Normalize = if true performs InstanceNorm2d on the output.
    Non_Lin = if true, applies point wise nonlinearity.
    All other variables are consistent with the SpectralConv2d_Uno class.
    """
    def __init__(self, in_codim, out_codim,dim1, dim2,modes1,modes2, Normalize = False, Non_Lin = True):
        super(OperatorBlock_2D,self).__init__()
        self.conv = SpectralConv2d_Uno(in_codim, out_codim, dim1,dim2,modes1,modes2)
        self.w = pointwise_op_2D(in_codim, out_codim, dim1,dim2)
        self.normalize = Normalize
        self.non_lin = Non_Lin
        if Normalize:
            self.normalize_layer = torch.nn.InstanceNorm2d(int(out_codim),affine=True)


    def forward(self,x, dim1 = None, dim2 = None):
        """
        input shape = (batch, in_codim, input_dim1,input_dim2)
        output shape = (batch, out_codim, dim1,dim2)
        """
        x1_out = self.conv(x,dim1,dim2)
        x2_out = self.w(x,dim1,dim2)
        x_out = x1_out + x2_out
        if self.normalize:
            x_out = self.normalize_layer(x_out)
        if self.non_lin:
            x_out = F.gelu(x_out)
        return x_out


class UNO2d(nn.Module):
    def __init__(self, in_channels, out_dim, width, pad = 6, factor = 1, initial_step = 10):
        super(UNO2d, self).__init__()

        self.in_width = in_channels
        self.width = width 
        
        self.padding = pad  # pad the domain if input is non-periodic

        self.fc_n1 = nn.Linear(self.in_width, self.width//2)

        self.fc0 = nn.Linear(self.width//2, self.width) 

        self.conv0 = OperatorBlock_2D(self.width, 2*factor*self.width,36, 36, 17, 17)

        self.conv1 = OperatorBlock_2D(2*factor*self.width, 4*factor*self.width, 18, 18, 7, 7, Normalize = True)

        self.conv2 = OperatorBlock_2D(4*factor*self.width, 4*factor*self.width, 18, 18, 7, 7)

        self.conv4 = OperatorBlock_2D(4*factor*self.width, 2*factor*self.width, 36, 36, 7, 7, Normalize = True)

        self.conv5 = OperatorBlock_2D(4*factor*self.width, self.width, 81, 81, 17, 17) # will be reshaped

        self.fc1 = nn.Linear(2*self.width, 1*self.width)
        self.fc2 = nn.Linear(1*self.width, out_dim)

    def forward(self, x, grid):
        x = torch.cat((x, grid), dim=-1)

        x_fc_1 = self.fc_n1(x)
        x_fc_1 = F.gelu(x_fc_1)

        x_fc0 = self.fc0(x_fc_1)
        x_fc0 = F.gelu(x_fc0)
        
        x_fc0 = x_fc0.permute(0, 3, 1, 2)
        
        # scale = math.ceil(x_fc0.shape[-1]/85)
        x_fc0 = F.pad(x_fc0, [0,self.padding, 0,self.padding])
        
        D1,D2 = x_fc0.shape[-2],x_fc0.shape[-1]

        x_c0 = self.conv0(x_fc0,D1//2,D2//2)

        x_c1 = self.conv1(x_c0,D1//4,D2//4)

        x_c2 = self.conv2(x_c1,D1//4,D2//4)
        
        x_c4 = self.conv4(x_c2 ,D1//2,D2//2)
        x_c4 = torch.cat([x_c4, x_c0], dim=1)

        x_c5 = self.conv5(x_c4,D1,D2)
        x_c5 = torch.cat([x_c5, x_fc0], dim=1)


        if self.padding!=0:
            x_c5 = x_c5[..., :-self.padding, :-self.padding]


        x_c5 = x_c5.permute(0, 2, 3, 1)

        x_fc1 = self.fc1(x_c5)
        x_fc1 = F.gelu(x_fc1)

        x_out = self.fc2(x_fc1)
        
        return x_out.unsqueeze(-2)

class SpectralConv3d_Uno(nn.Module):
    def __init__(self, in_codim, out_codim, dim1, dim2, dim3, modes1 = None, modes2 = None, modes3 = None):
        super(SpectralConv3d_Uno, self).__init__()

        in_codim = int(in_codim)
        out_codim = int(out_codim)
        self.in_channels = in_codim
        self.out_channels = out_codim
        self.dim1 = dim1
        self.dim2 = dim2
        self.dim3 = dim3
        
        if modes1 is not None:
            self.modes1 = modes1
            self.modes2 = modes2
            self.modes3 = modes3
        else:
            self.modes1 = dim1//2
            self.modes2 = dim2//2
            self.modes3 = dim3//2
            
        self.scale = (1 / (in_codim * self.modes1 * self.modes2 * self.modes3))
        # Note: Using the scale from FNO papers, often simplified
        
        self.weights1 = nn.Parameter(self.scale * torch.randn(in_codim, out_codim, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.randn(in_codim, out_codim, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(self.scale * torch.randn(in_codim, out_codim, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights4 = nn.Parameter(self.scale * torch.randn(in_codim, out_codim, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))

    # Complex multiplication
    def compl_mul3d(self, input, weights):
        # (batch, in_channel, x, y, z), (in_channel, out_channel, x, y, z) -> (batch, out_channel, x, y, z)
        return torch.einsum("bixyz,ioxyz->boxyz", input, weights)

    def forward(self, x, dim1 = None, dim2 = None, dim3 = None):
        """
        input shape = (batch, in_codim, input_dim1, input_dim2, input_dim3)
        output shape = (batch, out_codim, dim1, dim2, dim3)
        """
        if dim1 is not None:
            self.dim1, self.dim2, self.dim3 = dim1, dim2, dim3
        batchsize = x.shape[0]

        # Compute Fourier coefficients
        x_ft = torch.fft.rfftn(x, dim=[2, 3, 4], norm='forward') 
        # rfftn on the last three dimensions (D1, D2, D3)

        # Output tensor in Fourier space
        out_ft = torch.zeros(batchsize, self.out_channels, self.dim1, self.dim2, self.dim3//2 + 1, dtype=torch.cfloat, device=x.device)

        # Multiply relevant Fourier modes (4 corners in the Fourier domain for 3D RFFT)
        
        # Corner 1: [modes1, modes2, modes3]
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1)

        # Corner 2: [-modes1:, modes2, modes3] (Symmetry in D1)
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3], self.weights2)

        # Corner 3: [modes1, -modes2:, modes3] (Symmetry in D2 - usually handled by rfftn, but explicit weights often used)
        # Note: For 3D RFFT, weights are usually applied to the positive frequency components and the mirrored ones.
        # Since rfftn handles the last dimension (D3) as a real-to-complex transform, we only need to care about the D1 and D2 positive/negative indexing for complex/real weights.
        # Following common FNO 3D implementation structure:
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3)

        # Corner 4: [-modes1:, -modes2:, modes3] 
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4)
        
        # Return to physical space
        x = torch.fft.irfftn(out_ft, s=(self.dim1, self.dim2, self.dim3), dim=[2, 3, 4], norm='forward')
        return x
    
class pointwise_op_3D(nn.Module):
    def __init__(self, in_codim, out_codim, dim1, dim2, dim3):
        super(pointwise_op_3D, self).__init__()
        self.conv = nn.Conv3d(int(in_codim), int(out_codim), 1) # 1x1x1 convolution
        self.dim1 = int(dim1)
        self.dim2 = int(dim2)
        self.dim3 = int(dim3)

    def forward(self, x, dim1 = None, dim2 = None, dim3 = None):
        """
        input shape = (batch, in_codim, input_dim1, input_dim2, input_dim3)
        output shape = (batch, out_codim, dim1, dim2, dim3)
        """
        if dim1 is None:
            dim1, dim2, dim3 = self.dim1, self.dim2, self.dim3
            
        x_out = self.conv(x)

        # Interpolation to target size
        x_out = torch.nn.functional.interpolate(x_out, size = (dim1, dim2, dim3), mode = 'trilinear', align_corners=True)
        return x_out

class OperatorBlock_3D(nn.Module):
    def __init__(self, in_codim, out_codim, dim1, dim2, dim3, modes1, modes2, modes3, Normalize = False, Non_Lin = True):
        super(OperatorBlock_3D, self).__init__()
        
        # 1. Fourier Convolution (Spectral Operator)
        self.conv = SpectralConv3d_Uno(in_codim, out_codim, dim1, dim2, dim3, modes1, modes2, modes3)
        
        # 2. Pointwise Convolution (Linear Operator)
        self.w = pointwise_op_3D(in_codim, out_codim, dim1, dim2, dim3)
        
        self.normalize = Normalize
        self.non_lin = Non_Lin
        
        # Optional: SVD Kernel Components (Commented out, as in your 1D example)
        # self.lifting_dim = 128
        # self.num_eigenfunc = 8
        # self.H = 64
        # self.N_H = 4
        # self.psi = MLP1D(in_channel=in_codim, lifting_dim=self.lifting_dim, num_eigenfunc=self.num_eigenfunc, H=self.H, N_H=self.N_H) 
        # self.phi = MLP1D(in_channel=in_codim, lifting_dim=self.lifting_dim, num_eigenfunc=self.num_eigenfunc, H=self.H, N_H=self.N_H) 
        # self.svd = KernelOperator1D(lifting_dim=self.lifting_dim, num_eigenfunc=self.num_eigenfunc)
        # self.kernel_to_out = nn.Conv3d(self.lifting_dim, out_codim, 1)

        if Normalize:
            # Use BatchNorm3d or InstanceNorm3d, InstanceNorm3d is often preferred for UNO/FNO
            self.normalize_layer = torch.nn.InstanceNorm3d(int(out_codim), affine=True) 

    def forward(self, x, dim1 = None, dim2 = None, dim3 = None):
        """
        input shape = (batch, in_codim, input_dim1, input_dim2, input_dim3)
        output shape = (batch, out_codim, dim1, dim2, dim3)
        """
        x1_out = self.conv(x, dim1, dim2, dim3)
        x2_out = self.w(x, dim1, dim2, dim3)
        
        # x3_out (SVD Kernel) is omitted here, but would be added similarly to your 1D block:
        # x_out = x1_out + x2_out + x3_out
        
        x_out = x1_out + x2_out
        
        if self.normalize:
            x_out = self.normalize_layer(x_out)
        if self.non_lin:
            x_out = F.gelu(x_out)
        return x_out
    
class UNO3d(nn.Module):
    def __init__(self, in_channels, out_dim, width=32, pad=6, factor=1, initial_step=10, dims=(64, 64, 64)):
        super(UNO3d, self).__init__()

        self.in_width = in_channels
        self.out_dim = out_dim
        self.width = width
        self.padding = pad # pad the domain if input is non-periodic
        self.D1, self.D2, self.D3 = dims # Default spatial dimensions
        
        # Lift input features 
        self.fc_n1 = nn.Linear(initial_step * in_channels, self.width // 2) # +3 for grid (x, y, t)
        self.fc0 = nn.Linear(self.width // 2, self.width)

        # --- Encoder (Downsampling) ---
        # Level 0 (Initial)
        dim0 = self.width
        self.conv0 = OperatorBlock_3D(
            dim0, 2 * factor * dim0, 
            self.D1 // 2, self.D2 // 2, self.D3 // 2, 
            modes1=16, modes2=16, modes3=9
        )

        # Level 1
        dim1 = 2 * factor * dim0
        self.conv1 = OperatorBlock_3D(
            dim1, 4 * factor * dim0, 
            self.D1 // 4, self.D2 // 4, self.D3 // 4, 
            modes1=8, modes2=8, modes3=4, Normalize=True
        )

        # Level 2 (Bottleneck)
        dim2 = 4 * factor * dim0
        self.conv2 = OperatorBlock_3D(
            dim2, 4 * factor * dim0, 
            self.D1 // 4, self.D2 // 4, self.D3 // 4, 
            modes1=8, modes2=8, modes3=4
        )

        # --- Decoder (Upsampling) ---
        # Level 1
        self.conv4 = OperatorBlock_3D(
            dim2, 2 * factor * dim0, 
            self.D1 // 2, self.D2 // 2, self.D3 // 2, 
            modes1=8, modes2=8, modes3=4, Normalize=True
        )

        # Level 0 (Final)
        # Input: 2 * (2 * factor * dim0) for skip connection + upsampling output
        self.conv5 = OperatorBlock_3D(
            4 * factor * dim0, dim0, 
            self.D1, self.D2, self.D3, 
            modes1=16, modes2=16, modes3=9, Non_Lin=False
        ) 

        # Project features back to output dimension
        self.fc1 = nn.Linear(2 * self.width, 1 * self.width) # 2 * self.width because of final skip connection
        self.fc2 = nn.Linear(1 * self.width, out_dim * in_channels) # out_dim * num_vars (in_channels)

    def get_grid(self, shape, device):
        # The grid of the solution - needs to be adapted for 3D domain (x, y, z/t)
        batchsize, size_x, size_y, size_z = shape[0], shape[1], shape[2], shape[3]
        gridx = torch.linspace(0, 1, size_x, dtype=torch.float)
        gridy = torch.linspace(0, 1, size_y, dtype=torch.float)
        gridz = torch.linspace(0, 1, size_z, dtype=torch.float)

        grid = torch.stack(torch.meshgrid(gridx, gridy, gridz, indexing='ij'), dim=-1) # (D1, D2, D3, 3)
        grid = grid.reshape(1, size_x, size_y, size_z, 3).repeat([batchsize, 1, 1, 1, 1])
        return grid.to(device)


    def forward(self, x, grid):
        # x dim = [b, x1, x2, x3, t*v] (assuming a spacetime problem)
        b, x1, x2, x3, t, v = x.shape
        x = x.reshape(b, x1, x2, x3, t * v)
        # 1. Reshape and Lift Input: [b, x1, x2, x3, C] -> [b, x1, x2, x3, lifted_C]
        # x = torch.cat((x, grid), dim=-1) # Append spatial coordinates
        
        # Linear lifting
        x_fc_1 = self.fc_n1(x)
        x_fc_1 = F.gelu(x_fc_1)
        x_fc0 = self.fc0(x_fc_1)
        x_fc0 = F.gelu(x_fc0)
        
        # Permute to (batch, channels, D1, D2, D3) for Conv3D and SpectralConv3D
        x_fc0 = x_fc0.permute(0, 4, 1, 2, 3) 
        
        # Padding
        x_fc0_padded = F.pad(x_fc0, [0, self.padding, 0, self.padding, 0, self.padding])
        D1, D2, D3 = x_fc0_padded.shape[-3:] # New dimensions

        # --- Encoder (Down) ---
        x_c0 = self.conv0(x_fc0_padded, D1 // 2, D2 // 2, D3 // 2) # Skip 1
        x_c1 = self.conv1(x_c0, D1 // 4, D2 // 4, D3 // 4)
        
        # --- Bottleneck ---
        x_c2 = self.conv2(x_c1, D1 // 4, D2 // 4, D3 // 4)
        
        # --- Decoder (Up) ---
        x_c4 = self.conv4(x_c2, D1 // 2, D2 // 2, D3 // 2)
        x_c4 = torch.cat([x_c4, x_c0], dim=1) # Skip connection 1

        x_c5 = self.conv5(x_c4, D1, D2, D3)
        x_c5 = torch.cat([x_c5, x_fc0_padded], dim=1) # Skip connection 0

        # Unpadding
        if self.padding != 0:
            x_c5 = x_c5[..., :-self.padding, :-self.padding, :-self.padding]

        # Project output: (batch, channels, D1, D2, D3) -> (batch, D1, D2, D3, channels)
        x_c5 = x_c5.permute(0, 2, 3, 4, 1)

        # Final projection layers (MLP)
        x_fc1 = self.fc1(x_c5)
        x_fc1 = F.gelu(x_fc1)
        x_out = self.fc2(x_fc1)

        # Reshape to final output: [b, x1, x2, x3, out_dim, num_vars]
        out_shape = x_out.shape
        x_out = x_out.reshape(
            out_shape[0], out_shape[1], out_shape[2], out_shape[3], 
            self.out_dim, self.in_width
        ) 
        
        # Add a dummy dimension for consistency (like your FNO_maxwell output)
        return x_out.unsqueeze(-2)
    
    
    