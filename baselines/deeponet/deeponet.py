# coding=utf-8
import torch
import torch.nn as nn
# coding=utf-8
import os
import h5py
import torch
import torch.nn.functional as F
from torch.nn import Identity
from torch.utils.data import Dataset
import numpy as np
import random
import math as mt
import collections
from functools import wraps
from time import time

def _get_act(act):
    if callable(act):
        return act

    if act == 'tanh':
        func = torch.tanh
    elif act == 'gelu':
        func = F.gelu
    elif act == 'relu':
        func = F.relu_
    elif act == 'elu':
        func = F.elu_
    elif act == 'leaky_relu':
        func = F.leaky_relu_
    elif act == 'none':
        func = Identity()
    else:
        raise ValueError(f'{act} is not supported')
    return func

def _get_initializer(initializer: str = "Glorot normal"):

    INITIALIZER_DICT = {
        "Glorot normal": torch.nn.init.xavier_normal_,
        "Glorot uniform": torch.nn.init.xavier_uniform_,
        "He normal": torch.nn.init.kaiming_normal_,
        "He uniform": torch.nn.init.kaiming_uniform_,
        "zeros": torch.nn.init.zeros_,
    }
    return INITIALIZER_DICT[initializer]




class MLP(nn.Module):
    """Fully-connected neural network."""

    def __init__(self, layer_sizes, activation, kernel_initializer):
        super().__init__()
        self.activation = _get_act(activation)
        initializer = _get_initializer(kernel_initializer)
        initializer_zero = _get_initializer("zeros")

        self.linears = torch.nn.ModuleList()
        for i in range(1, len(layer_sizes)):
            self.linears.append(
                torch.nn.Linear(
                    layer_sizes[i - 1], layer_sizes[i], dtype=torch.float32
                )
            )
            initializer(self.linears[-1].weight)
            initializer_zero(self.linears[-1].bias)

    def forward(self, inputs):
        x = inputs
        for linear in self.linears[:-1]:
            x = self.activation(linear(x))
        x = self.linears[-1](x)
        return x

class Modified_MLP(nn.Module):
    def __init__(self, layer_sizes, activation, kernel_initializer) -> None:
        super().__init__()
        self.activation = _get_act(activation)
        initializer = _get_initializer(kernel_initializer)
        initializer_zero = _get_initializer("zeros")
        self.linears = torch.nn.ModuleList()
        for i in range(1, len(layer_sizes)):
            self.linears.append(
                torch.nn.Linear(
                    layer_sizes[i - 1], layer_sizes[i], dtype=torch.float32
                )
            )
            initializer(self.linears[-1].weight)
            initializer_zero(self.linears[-1].bias)
        self.linear1=torch.nn.Linear(layer_sizes[0], layer_sizes[1], dtype=torch.float32)
        self.linear2=torch.nn.Linear(layer_sizes[0], layer_sizes[1], dtype=torch.float32)
        initializer(self.linear1.weight),initializer(self.linear2.weight)
        initializer_zero(self.linear1.bias),initializer_zero(self.linear2.bias)
    def forward(self, inputs):
        U = self.activation(self.linear1(inputs))
        V = self.activation(self.linear2(inputs))
        for linear in self.linears[:-1]:
            outputs=torch.sigmoid(linear(inputs))
            inputs= outputs*U + (1-outputs)* V
        outputs = self.linears[-1](inputs)
        return outputs


class DeepONet(nn.Module):
    """Deep operator network.

    Args:
        layer_sizes_branch: A list of integers as the width of a fully connected network,
            or `(dim, f)` where `dim` is the input dimension and `f` is a network
            function. The width of the last layer in the branch and trunk net should be
            equal.
        layer_sizes_trunk (list): A list of integers as the width of a fully connected
            network.
        activation: If `activation` is a ``string``, then the same activation is used in
            both trunk and branch nets. If `activation` is a ``dict``, then the trunk
            net uses the activation `activation["trunk"]`, and the branch net uses
            `activation["branch"]`.
    """

    def __init__(
        self,
        layer_sizes_branch,
        layer_sizes_trunk,
        activation,
        kernel_initializer,
    ):
        super().__init__()
        if isinstance(activation, dict):
            activation_branch = _get_act(activation["branch"])
            self.activation_trunk = _get_act(activation["trunk"])
        else:
            activation_branch = self.activation_trunk = _get_act(activation)
        if callable(layer_sizes_branch[0]):
            # User-defined network
            self.branch = layer_sizes_branch[0]
        else:
            # Fully connected network
            self.branch = MLP(layer_sizes_branch, activation_branch, kernel_initializer)
        self.trunk = MLP(layer_sizes_trunk, self.activation_trunk, kernel_initializer)
        self.b = torch.nn.parameter.Parameter(torch.tensor(0.0))

    def forward(self, inputs):
        x_func = inputs[0]
        x_loc = inputs[1]
        # Branch net to encode the input function
        x_func = self.branch(x_func)
        # Trunk net to encode the domain of the output function
        x_loc = self.activation_trunk(self.trunk(x_loc))
        # Dot product
        if x_func.shape[-1] != x_loc.shape[-1]:
            raise AssertionError(
                "Output sizes of branch net and trunk net do not match."
            )
        x = torch.einsum("bi,bi->b", x_func, x_loc)
        x = torch.unsqueeze(x, 1)
        # Add bias
        x += self.b
        return x

class DeepONetCartesianProd(nn.Module):
    """Deep operator network for dataset in the format of Cartesian product.

    Args:
        layer_sizes_branch: A list of integers as the width of a fully connected network,
            or `(dim, f)` where `dim` is the input dimension and `f` is a network
            function. The width of the last layer in the branch and trunk net should be
            equal.
        layer_sizes_trunk (list): A list of integers as the width of a fully connected
            network.
        activation: If `activation` is a ``string``, then the same activation is used in
            both trunk and branch nets. If `activation` is a ``dict``, then the trunk
            net uses the activation `activation["trunk"]`, and the branch net uses
            `activation["branch"]`.
    """

    def __init__(
        self,
        layer_sizes_branch,
        layer_sizes_trunk,
        activation,
        kernel_initializer,
        base_model = "MLP"    # or Modified_MLP 
    ):
        super().__init__()
        if isinstance(activation, dict):
            activation_branch = _get_act(activation["branch"])
            self.activation_trunk = _get_act(activation["trunk"])
        else:
            activation_branch = self.activation_trunk = _get_act(activation)
        base_model= MLP if base_model=="MLP" else Modified_MLP
        if callable(layer_sizes_branch[0]):
            # User-defined network
            self.branch = layer_sizes_branch[0]
        else:
            self.branch = base_model(layer_sizes_branch, activation_branch, kernel_initializer)
        self.trunk = base_model(layer_sizes_trunk, self.activation_trunk, kernel_initializer)
        self.b = torch.nn.parameter.Parameter(torch.tensor(0.0))

    def forward(self, inputs):
        x_func = inputs[0]
        x_loc = inputs[1]
        # Branch net to encode the input function
        x_func = self.branch(x_func)
        # Trunk net to encode the domain of the output function
        x_loc = self.activation_trunk(self.trunk(x_loc))
        # Dot product
        if x_func.shape[-1] != x_loc.shape[-1]:
            raise AssertionError(
                "Output sizes of branch net and trunk net do not match."
            )
        x = torch.einsum("bi,ni->bn", x_func, x_loc)
        # Add bias
        x += self.b
        return x

class DeepONetCartesianProd3D(DeepONetCartesianProd):
    def __init__(
        self,
        size,
        in_channel_branch: int,
        query_dim: int = 3,
        out_channel: int = 1,   # out_dim
        num_vars: int = 1,      # v
        activation: str = "relu",
        kernel_initializer: str = "Glorot normal",
        base_model="MLP",
    ):
        self.out_dim = out_channel
        self.v = num_vars
        Ctot = self.out_dim * self.v           # total output channels
        self.Ctot = Ctot                # keep meaning consistent

        if isinstance(size, (tuple, list)):
            n_points = int(np.prod(size))
        else:
            n_points = int(size) ** 3

        branch_in = in_channel_branch * n_points

        layer_sizes_branch = [branch_in] + [128]*4 + [128*Ctot]
        layer_sizes_trunk  = [3*num_vars] + [128]*5 + [128*Ctot]

        super().__init__(layer_sizes_branch, layer_sizes_trunk,
                         activation, kernel_initializer, base_model)

        self.query_dim = query_dim
        self.b = nn.Parameter(torch.zeros(Ctot, dtype=torch.float32))  # <-- Ctot, not out_dim

    def forward(self, x_func, x_loc):
        B, x1, x2, x3, t, v_in = x_func.shape
        x_func = x_func.reshape(B, -1)

        if x_loc.dim() >= 1 and x_loc.shape[0] == B:
            x_loc = x_loc[0]

        x_loc = x_loc.reshape(x1*x2*x3, -1)
        N = x_loc.shape[0]
        assert N == x1*x2*x3, f"N={N} but x1*x2*x3={x1*x2*x3}"
        
        # print("x_func", x_func.shape)
        # print("x_loc", x_loc.shape)

        x_func = self.branch(x_func)                       # (B, 128*Ctot)
        x_loc  = self.activation_trunk(self.trunk(x_loc))  # (N, 128*Ctot)
        # print(x_func.shape)

        x_func = x_func.reshape(B, self.Ctot, -1)   # (B, Ctot, 128)
        x_loc  = x_loc.reshape(N, self.Ctot, -1)    # (N, Ctot, 128)

        out = torch.einsum("bci,nci->bnc", x_func, x_loc)
        out = out + self.b.view(1, 1, self.Ctot)

        out = out.view(B, x1, x2, x3, self.Ctot)    # (B,X,Y,Z,Ctot)
        out = out.view(B, x1, x2, x3, self.out_dim, self.v)
        return out

class DeepONetCartesianProd2D(DeepONetCartesianProd): 
    #   For multiple outputs, we choose the second approach mentioned in "https://arxiv.org/abs/2111.05512", i.e. split 
    # the output of both the branch and the trunk into n groups, and the k-th groups outputs the k-th solution.
    def __init__(self,
        size :int = 256,
        in_channel_branch: int = 1,
        query_dim: int = 1 ,
        out_channel: int = 1 ,
        activation: str = "relu",
        kernel_initializer: str = "Glorot normal",
        base_model = "MLP"):
        layer_sizes_branch = [in_channel_branch*size**2]+[128]*4+[128*out_channel]
        layer_sizes_trunk= [query_dim]+[128]*4+[128*out_channel]
        super().__init__(layer_sizes_branch,layer_sizes_trunk,activation,kernel_initializer,base_model)
        self.out_channel = out_channel
        self.b = torch.nn.parameter.Parameter(torch.zeros(out_channel,dtype=torch.float32))
        self.query_dim=query_dim

    def forward(self, x_func, x_loc):
        # x_func = inputs[0]
        x_loc = x_loc[0]
        # print(x_loc.shape, x_func.shape)
        batchsize=x_func.shape[0]
        x_func = x_func.reshape([batchsize,-1]) 
        grid_shape = x_loc.shape[:-1]
        x_loc = x_loc.reshape([-1,self.query_dim])  #(num_point, query_dim)
        # print(x_loc.shape, x_func.shape)
        num_points=x_loc.shape[0]
        # Branch net to encode the input function
        x_func = self.branch(x_func.reshape([batchsize,-1]))
        # Trunk net to encode the domain of the output function
        x_loc = self.activation_trunk(self.trunk(x_loc))
        # print(x_loc.shape, x_func.shape)
        # Dot product
        if x_func.shape[-1] != x_loc.shape[-1]:
            raise AssertionError(
                "Output sizes of branch net and trunk net do not match."
            )
        x_func = x_func.reshape([batchsize,self.out_channel,-1])
        x_loc = x_loc.reshape([num_points,self.out_channel,-1])
        # print(x_loc.shape, x_func.shape)
        x = torch.einsum("bci,nci->bnc", x_func, x_loc)
        # print(x.shape)
        # Add bias
        x += self.b
        # print(x.shape)
        return x.reshape(x.shape[0], -1)
    
class DeepONetCartesianProd1D(DeepONetCartesianProd):
    #   For multiple outputs, we choose the second approach mentioned in "https://arxiv.org/abs/2111.05512", i.e. split 
    # the output of both the branch and the trunk into n groups, and the k-th groups outputs the k-th solution.
    def __init__(self,
        size :int = 256,
        in_channel_branch: int = 1,
        query_dim: int = 1 ,
        out_channel: int = 1 ,
        activation: str = "relu",
        kernel_initializer: str = "Glorot normal",
        base_model="MLP"):
        layer_sizes_branch= [in_channel_branch*size]+[128]*4+[128*out_channel]
        layer_sizes_trunk= [query_dim]+[128]*3+[128*out_channel]
        super().__init__(layer_sizes_branch,layer_sizes_trunk,activation,kernel_initializer,base_model)
        self.out_channel = out_channel
        self.b = torch.nn.parameter.Parameter(torch.zeros(out_channel,dtype=torch.float32))
        self.query_dim=query_dim

    def forward(self, x_func, x_loc):
        # x_func = inputs[0]
        x_loc = x_loc[0]
        # print(x_func.shape, x_loc.shape)
        grid_shape = x_loc.shape[:-1]
        # print(grid_shape)
        x_loc = x_loc.reshape([-1,self.query_dim])  #(num_point, query_dim)
        # print(x_loc.shape)
        num_points=x_loc.shape[0]
        batchsize=x_func.shape[0]
        x_func = x_func.reshape([batchsize,-1])
        # print(x_func.shape)
        # Branch net to encode the input function
        
        x_func = self.branch(x_func)
        # Trunk net to encode the domain of the output function
        x_loc = self.activation_trunk(self.trunk(x_loc))
        # print(x_func.shape, x_loc.shape)
        # Dot product
        if x_func.shape[-1] != x_loc.shape[-1]:
            raise AssertionError(
                "Output sizes of branch net and trunk net do not match."
            )
        x_func = x_func.reshape([batchsize,self.out_channel,-1])
        x_loc = x_loc.reshape([num_points,self.out_channel,-1])
        # print(x_func.shape, x_loc.shape)
        x = torch.einsum("bci,nci->bnc", x_func, x_loc)
        # print(x.shape)
        # Add bias
        x += self.b
        # print( x.shape)
        return x.reshape(x.shape[0], -1)