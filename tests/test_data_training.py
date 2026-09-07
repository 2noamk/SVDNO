import copy
import json
import numpy as np
import h5py
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from sfo.data import PDETrajectoryDataset, split_trajectories, reduce_spatial, validate_domain
from sfo.metrics import relative_l2, per_sample_metrics, confidence_interval
from sfo.train import run, evaluate, identity_normalization


@pytest.fixture
def tensor_file(tmp_path):
    path = tmp_path / 'format_fixture.h5'
    # Encoded indices, deliberately not a PDE dataset or experimental result.
    values = 1 + np.arange(30 * 5 * 16).reshape(30, 5, 16).astype(np.float32) / 1000
    with h5py.File(path, 'w') as f:
        f['tensor'] = values
        f['x-coordinate'] = (np.arange(16) + .5) / 16
        f['t-coordinate'] = np.arange(5) / 4
    return path, values


def small_config():
    return {'name':'unit_test_format_fixture','data':{'layout':'tensor','variables':1,'target_shape':[8],
             'time_selection':{'count':3},'input_frames':1,'include_initial_target':True,'expected_output_frames':3},
            'domain':{'lengths':[1.],'boundaries':['periodic']}, 'split':{'policy':'train_valid_test','seed':7},
            'normalization':'none','model':{'rank':6,'width':4,'depth':2,'rate_min':1.,'rate_max':16.,'quadrature':32},
            'training':{'epochs':2,'batch_size':5,'learning_rate':.001,'weight_decay':.0001,'step_size':1,'gamma':.5}}


def test_tensor_axes_split_and_no_dropped_examples(tensor_file):
    path, values = tensor_file
    dataset = PDETrajectoryDataset(path, small_config()['data'])
    x, y = dataset[4]
    np.testing.assert_array_equal(x.numpy().ravel(), values[4, 0, ::2])
    np.testing.assert_array_equal(y.numpy(), values[4, ::2, ::2].T)
    parts, manifest = split_trajectories(dataset, {'policy':'paper_holdout'})
    assert len(parts['train']) == 27 and len(parts['valid']) == 3
    assert not set(manifest['ids']['train']) & set(manifest['ids']['valid'])
    assert sum(len(x) for x, y in DataLoader(parts['valid'], batch_size=50)) == 3


def test_multivariable_group_layout(tmp_path):
    path = tmp_path / 'group_fixture.h5'
    values = np.arange(3 * 4 * 6 * 2).reshape(3, 4, 6, 2).astype(np.float32) + 1
    with h5py.File(path, 'w') as f:
        for k in range(3):
            g = f.create_group(str(k))
            g['data'] = values + k
            g['grid/x'] = np.arange(4)
            g['grid/y'] = np.arange(6)
            g['grid/t'] = np.arange(3)
    config = {'layout':'groups','variables':2,'target_shape':[4,6],'time_selection':'all','include_initial_target':False}
    ds = PDETrajectoryDataset(path, config)
    x, y = ds[0]
    assert x.shape == (4, 6, 2) and y.shape == (4, 6, 4)
    np.testing.assert_array_equal(y[..., 0], values[1, ..., 0])
    np.testing.assert_array_equal(y[..., 3], values[2, ..., 1])
    with h5py.File(path, 'r+') as f:
        f['1/grid/t'][...] = np.arange(3) * 2
    with pytest.raises(ValueError, match='Sample-varying output times'):
        ds[1]
    config['variables'] = 1
    with pytest.raises(ValueError, match='Do not silently drop'):
        PDETrajectoryDataset(path, config)


def test_block_averaging_preserves_variable_axes_and_mean():
    x = np.arange(3*8*12*2).reshape(3,8,12,2).astype(float)
    y = reduce_spatial(x, (4,4), 'cell_average')
    assert y.shape == (3,4,4,2)
    np.testing.assert_allclose(y[1,2,1], x[1,4:6,3:6].mean((0,1)))
    np.testing.assert_allclose(y.mean((1,2)), x.mean((1,2)))


def test_physical_domain_mismatch_is_rejected(tensor_file):
    path, _ = tensor_file
    ds = PDETrajectoryDataset(path, small_config()['data'])
    validate_domain(ds, {'lengths':[1.]})
    with pytest.raises(ValueError, match='Physical domain length'):
        validate_domain(ds, {'lengths':[2.]})


def test_zero_slice_metrics_are_explicitly_undefined():
    target = torch.tensor([[[1., 0., 0.], [1., 0., 0.]]])
    scores = per_sample_metrics(target.clone(), target, input_frames_in_target=1)
    assert scores['relative_l2'].item() == 0
    for name in ('final_time_relative_l2', 'last_half_relative_l2', 'future_relative_l2'):
        assert torch.isnan(scores[name]).all()


def test_metrics_are_mean_of_example_ratios_not_global_ratio():
    y = torch.tensor([[[1.]], [[100.]], [[3.]]])
    pred = torch.tensor([[[2.]], [[100.]], [[0.]]])
    scores = relative_l2(pred, y)
    torch.testing.assert_close(scores, torch.tensor([1.,0.,1.]))
    assert scores.mean().item() == pytest.approx(2/3)
    with pytest.raises(ValueError, match='zero target'):
        relative_l2(torch.ones(1,3), torch.zeros(1,3))
    metrics = per_sample_metrics(pred, y)
    torch.testing.assert_close(metrics['absolute_linf'], torch.tensor([1.,0.,3.]))
    ci = confidence_interval([1., 2., 3.])
    assert ci['mean'] == 2 and ci['ci95_half_width'] > 1.96 / np.sqrt(3)


def test_runner_real_training_checkpoints_and_reproducibility(tensor_file, tmp_path):
    path, _ = tensor_file
    cfg = small_config()
    a = run(cfg, path, tmp_path/'a', seed=7)
    b = run(cfg, path, tmp_path/'b', seed=7)
    assert a['test']['examples'] == 3
    assert a['last_validation']['relative_l2_percent'] == b['last_validation']['relative_l2_percent']
    assert a['best_validation']['relative_l2_percent'] <= a['last_validation']['relative_l2_percent']
    assert (tmp_path/'a/best.pt').exists() and (tmp_path/'a/last.pt').exists()
    assert json.loads((tmp_path/'a/result.json').read_text())['status'] == 'completed'
    with pytest.raises(FileExistsError):
        run(cfg, path, tmp_path/'a', seed=7)


def test_resume_after_checkpoint_matches_uninterrupted(tensor_file, tmp_path, monkeypatch):
    import sfo.train as training
    path, _ = tensor_file
    cfg = small_config()
    full = run(cfg, path, tmp_path/'full', seed=3)
    original = training.save_checkpoint
    def interrupted(path, state):
        original(path, state)
        if path.name == 'last.pt':
            raise RuntimeError('simulated interruption after checkpoint')
    monkeypatch.setattr(training, 'save_checkpoint', interrupted)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        run(cfg, path, tmp_path/'resumed', seed=3)
    monkeypatch.setattr(training, 'save_checkpoint', original)
    resumed = run(cfg, path, tmp_path/'resumed', seed=3, resume=True)
    assert resumed['last_validation']['relative_l2_percent'] == full['last_validation']['relative_l2_percent']
    assert resumed['test']['relative_l2_percent'] == full['test']['relative_l2_percent']


def test_legacy_evaluator_batch_three(tensor_file, monkeypatch):
    from train_model import train_and_test
    from utils import MaxError
    model = torch.nn.Linear(1, 1)
    x = torch.ones(3, 4, 1)
    y = 2 * x
    loader = DataLoader(TensorDataset(x, y), batch_size=3)
    values = train_and_test(model, loader, loader, 3, 3, 1, 3, .001, 100, .5, 4,
                            out_dim=1, no_orth=True, device='cpu')
    assert all(np.isfinite(v) for v in values)
    assert MaxError(torch.tensor([[1.,3.],[4.,0.]]), torch.zeros(2,2)) == 7


def test_baseline_train_eval_coordinates_identical():
    from baselines.train_baseline import train_and_test_grid
    class GridProbe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))
            self.grids = []
        def forward(self, x, grid):
            self.grids.append((self.training, grid.detach().clone()))
            return x * self.w
    model = GridProbe()
    x = torch.ones(3,4,5,1)
    loader = DataLoader(TensorDataset(x, x*2), batch_size=3)
    train_and_test_grid(model, loader, loader, 3,3,1,3,3,.001,100,.5,(4,5),out_dim=1,device='cpu')
    assert model.grids[0][0] and not model.grids[1][0]
    torch.testing.assert_close(model.grids[0][1], model.grids[1][1])


@pytest.mark.parametrize('dimension',[1,2,3])
def test_fno_matched_runner_adapter(dimension):
    from types import SimpleNamespace
    from sfo.train import FNOAdapter
    ds=SimpleNamespace(in_channels=2,out_channels=6,dimension=dimension)
    model=FNOAdapter(ds,{'width':4,'modes':2})
    shape=(6,)*dimension
    x=torch.randn(2,*shape,2)
    grid=torch.stack(torch.meshgrid(*(torch.arange(6)/6 for _ in shape),indexing='ij'),-1)
    out=model(x,grid)
    assert out.shape==(2,*shape,6)
    out.square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())
