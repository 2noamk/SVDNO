from types import SimpleNamespace

import pytest
import torch

from sfo.svdno import SVDNOAdapter
from sfo.train import FNOAdapter, training_loss, identity_normalization, run
from test_data_training import tensor_file, small_config


def dataset(shape, inputs=1, outputs=3, length=1.):
    coords = torch.stack(torch.meshgrid(*[torch.linspace(0, length, n) for n in shape], indexing='ij'), -1)
    return SimpleNamespace(shape=shape, dimension=len(shape), in_channels=inputs,
                           out_channels=outputs, coordinates=coords)


@pytest.mark.parametrize('dimension,kind', [(1, 'mlp'), (1, 'lstm'), (2, 'mlp')])
def test_svd_adapter_matches_reference_outputs_and_gradients(dimension, kind):
    # Reference 2D uses [0,3] coordinates; setting its quadrature range to 3
    # removes the known coordinate bug for this equivalence test.
    length = 1. if dimension == 1 else 3.
    ds = dataset((7,)*dimension, length=length)
    cfg = dict(width=4, rank=2, hidden=3, hidden_layers=2, depth=2, singular_net=kind, grid_range=length)
    model = SVDNOAdapter(ds, cfg, {'lengths':[length]*dimension, 'boundaries':['zero']*dimension}).double()
    if dimension == 1:
        from svd1d import SVD1d, MLP1D, LSTM1D
        original = SVD1d(2, 2, 3, 2, 4, length, 7, kernel_layers=2,
                         out_dim=3, mlp_type=LSTM1D if kind == 'lstm' else MLP1D, device='cpu').double()
    else:
        from svd2d import SVD2d
        original = SVD2d(3, 2, 3, 2, 4, length, (7,7), kernel_layers=2, out_dim=3, device='cpu').double()
    own = dict(model.core.named_parameters())
    for name, p in original.named_parameters():
        if name in own:
            p.data.copy_(own[name])
    # Original get_grid always generates float32, even for double models.
    original.full_x_grid = original.full_x_grid.double()
    if dimension == 2:
        original.full_y_grid = original.full_y_grid.double()
    x = torch.randn(2, *ds.shape, 1, dtype=torch.double, requires_grad=True)
    y = model(x, ds.coordinates.double())
    expected, gp, gs = original(x)
    eye = torch.eye(2, dtype=torch.double)
    orth = (gp-eye).square().mean() + (gs-eye).square().mean()
    torch.testing.assert_close(y, expected, atol=1e-9, rtol=1e-7)
    torch.testing.assert_close(model.auxiliary_loss(), orth, atol=1e-9, rtol=1e-7)
    a = y.square().mean() + model.auxiliary_loss()
    b = expected.square().mean() + orth
    ga = torch.autograd.grad(a, [x, *[p for n,p in own.items() if not n.startswith('kernel.')]])
    gb = torch.autograd.grad(b, [x, *[dict(original.named_parameters())[k] for k in own if not k.startswith('kernel.')]])
    for u, v in zip(ga, gb):
        torch.testing.assert_close(u, v, atol=1e-8, rtol=2e-6)


def test_svd_multifield_wrapper_auxiliary_loss_and_checkpoint():
    ds = dataset((6,9), inputs=20, outputs=12)
    cfg = dict(width=5, rank=3, hidden=4, hidden_layers=2, depth=2)
    model = SVDNOAdapter(ds, cfg, {'lengths':[1.,1.], 'boundaries':['zero','zero']})
    x = torch.randn(2, 6, 9, 20)
    pred = model(x, ds.coordinates)
    loss, _, auxiliary = training_loss(model, pred, torch.ones_like(pred),
                                        identity_normalization(ds, 'cpu'), {})
    loss.backward()
    assert auxiliary.item() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    restored = SVDNOAdapter(ds, cfg, {'lengths':[1.,1.], 'boundaries':['zero','zero']})
    restored.load_state_dict(model.state_dict())
    model.eval(); restored.eval()
    torch.testing.assert_close(model(x, ds.coordinates), restored(x, ds.coordinates))
    assert not torch.allclose(model(x, ds.coordinates), model(x.flip(0), ds.coordinates))


def test_standardized_loss_unit_invariance():
    m = torch.nn.Identity()
    p = torch.randn(2, 8, 4, requires_grad=True)
    y = torch.randn_like(p)
    norm = {'y_std':torch.tensor([1.,2.,3.,4.])}
    cfg = {'objective':'standardized_mse', 'loss_reduction':'mean'}
    scale = torch.tensor([10.,.1,2.,3.])
    a = training_loss(m, p, y, norm, cfg)[0]
    b = training_loss(m, p*scale, y*scale, {'y_std':norm['y_std']*scale}, cfg)[0]
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(torch.autograd.grad(a, p)[0], torch.autograd.grad(b, p)[0])


def test_recovered_fno_counts():
    for dimension, config, count, real in [(1, {'width':64,'modes':16},300325,562469),
                                           (2, {'width':20,'modes':12},478277,939077)]:
        model = FNOAdapter(dataset((32,)*dimension, outputs=101), config)
        assert sum(p.numel() for p in model.parameters()) == count
        assert sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters()) == real


def test_svd_runner_keeps_auxiliary_loss_and_independent_metrics(tensor_file, tmp_path):
    path, _ = tensor_file
    cfg = small_config()
    cfg['svdno'] = dict(width=4, rank=2, hidden=3, hidden_layers=2, depth=2)
    cfg['training'].update(objective='standardized_mse', loss_reduction='mean')
    cfg['normalization'] = 'train_channel'
    result = run(cfg, path, tmp_path/'run', variant='svdno')
    assert result['status'] == 'completed' and result['test'] is not None
    assert result['selection'] == 'minimum validation supervised_objective'
    import json
    history = [json.loads(l) for l in (tmp_path/'run'/'history.jsonl').read_text().splitlines()]
    assert all(row['train_auxiliary_loss'] > 0 for row in history)
