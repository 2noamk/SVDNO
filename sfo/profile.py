"""Shape-only forward/backward profile, not a PDE accuracy experiment."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
import torch

from .train import build_model


def profile(config, variant='sfo', batch_size=1, device='cpu'):
    data=config['data']; shape=tuple(data['target_shape']); dimension=len(shape)
    variables=data['variables']; frames=data['expected_output_frames']
    constants=2 if data['layout']=='well' and data.get('dataset_name')=='shear_flow' else 0
    stub=SimpleNamespace(dimension=dimension,shape=shape,in_channels=data['input_frames']*variables+constants,
                         out_channels=frames*variables)
    tic=time.perf_counter()
    model=build_model(stub,config,variant).to(device)
    x=torch.randn(batch_size,*shape,stub.in_channels,device=device)
    axes=[(torch.arange(n,device=device)+.5)*length/n for n,length in zip(shape,config['domain']['lengths'])]
    grid=torch.stack(torch.meshgrid(*axes,indexing='ij'),-1)
    # Warm-up also builds the fixed physical spectrum once.
    model(x,grid).square().mean().backward()
    model.zero_grad(set_to_none=True)
    if str(device).startswith('cuda'):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    setup=time.perf_counter()-tic
    tic=time.perf_counter()
    out=model(x,grid)
    out.square().mean().backward()
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()
    seconds=time.perf_counter()-tic
    finite=all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    if not finite:
        raise FloatingPointError('Nonfinite profile gradients')
    return {'name':config['name'],'variant':variant,'device':str(device),'batch_size':batch_size,
            'parameters_numel':sum(p.numel() for p in model.parameters()),
            'real_scalar_parameters':sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters()),
            'input_shape':list(x.shape),'output_shape':list(out.shape),'setup_and_warmup_seconds':setup,
            'one_forward_backward_seconds':seconds,'finite_gradients':finite,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None,
            'note':'Random tensors test shapes and resource use only. No dataset accuracy, training speed claim, or tuned hyperparameters.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--variant',default='sfo',choices=['sfo','legacy','radial','fno'])
    p.add_argument('--device',default='cpu');p.add_argument('--batch-size',type=int,default=1)
    a=p.parse_args();torch.set_num_threads(4)
    print(json.dumps(profile(json.loads(Path(a.config).read_text()),a.variant,a.batch_size,a.device),indent=2))


if __name__=='__main__':
    main()
