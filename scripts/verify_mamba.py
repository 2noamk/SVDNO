"""Verify the unchanged MambaGalerkin CUDA scan and driver on an allocated GPU."""

import argparse
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from sfo.mamba import MambaGalerkinAdapter, model_options
from sfo.train import atomic_json


def reference_scan(u, delta, A, B, C, D, bias):
    """Differentiable reference for the real-valued selective-scan recurrence."""
    delta = torch.nn.functional.softplus(delta + bias[None, :, None])
    B = B.repeat_interleave(u.shape[1]//B.shape[1], dim=1)
    C = C.repeat_interleave(u.shape[1]//C.shape[1], dim=1)
    h = u.new_zeros(u.shape[0], u.shape[1], A.shape[1])
    ys = []
    for t in range(u.shape[-1]):
        h = torch.exp(delta[:, :, t, None]*A[None])*h + delta[:, :, t, None]*B[:, :, :, t]*u[:, :, t, None]
        ys.append((h*C[:, :, :, t]).sum(-1)+D[None]*u[:, :, t])
    return torch.stack(ys, -1)


def check(original_root, output):
    if not torch.cuda.is_available():
        raise RuntimeError('This check requires an allocated GPU')
    torch.set_num_threads(4)
    torch.manual_seed(17)
    from sfo.vendor.mamba_galerkin.mamba_ops import SelectiveScan
    shapes = [(2,8,11),(2,8,11),(8,3),(2,2,3,11),(2,2,3,11),(8,),(8,)]
    args = [torch.randn(*s, device='cuda').requires_grad_() for s in shapes]
    args[2] = (-torch.rand(8,3,device='cuda')).requires_grad_()
    actual = SelectiveScan.apply(*args[:6], args[6], True, 1)
    expected = reference_scan(*args)
    weight = torch.randn_like(actual)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    actual_grad = torch.autograd.grad((actual*weight).sum(), args)
    expected_grad = torch.autograd.grad((expected*weight).sum(), args)
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=2e-4)
    sys.path.insert(0, str(original_root))
    Original = importlib.import_module('libs.model_mamba').FourierTransformerNew
    rows = []
    for dimension in (1,2):
        shape = (32,)*dimension
        axes = [torch.linspace(0,1,n) for n in shape]
        coords = torch.stack(torch.meshgrid(*axes,indexing='ij'),-1).cuda()
        ds = SimpleNamespace(dimension=dimension,shape=shape,in_channels=2,out_channels=6)
        cfg = dict(width=32,depth=2,decoder_width=8,modes=6,state_size=16)
        wrapper = MambaGalerkinAdapter(ds,cfg).cuda()
        original = Original(**model_options(ds,cfg)).cuda()
        original.load_state_dict(wrapper.core.state_dict(),strict=True)
        x = torch.randn(2,*shape,2,device='cuda',requires_grad=True)
        a = wrapper(x,coords)
        p = coords.flatten(0,-2).unsqueeze(0).expand(2,-1,-1)
        b = original(x.flatten(1,-2),p).reshape_as(a)
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
        ga = torch.autograd.grad(a.square().mean(), [x,*wrapper.parameters()])
        gb = torch.autograd.grad(b.square().mean(), [x,*original.parameters()])
        for v,w in zip(ga,gb):
            torch.testing.assert_close(v,w,atol=1e-6,rtol=1e-5)
        optimizer = torch.optim.Adam(wrapper.parameters(),lr=.001)
        losses = []
        for _ in range(6):
            optimizer.zero_grad(set_to_none=True)
            prediction = wrapper(x.detach(),coords)
            loss = (prediction-x.detach()[..., :1].expand_as(prediction)).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.parameters(),.99,error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        if not all(torch.isfinite(torch.tensor(losses))) or losses[-1] >= losses[0]:
            raise RuntimeError('Mamba driver did not reduce its fixed-batch smoke-test loss')
        rows.append({'dimension':dimension,'shape':shape,'losses':losses,'reference_output_and_gradients':'passed'})
    result={'status':'passed','gpu':torch.cuda.get_device_name(),'torch':str(torch.__version__),
            'selective_scan_reference_forward_backward':'passed','driver_checks':rows,
            'purpose':'Numerical/model integration verification, not PDE accuracy evidence'}
    atomic_json(output,result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original-root',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    check(Path(a.original_root),a.output)
