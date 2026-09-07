import itertools
import numpy as np
import pytest
import torch
from scipy.integrate import quad

from sfo.filters import GaussianMixture, hankel_bank, discretize, gaussian_tent_weights
from sfo.model import SFO, FilterConvolution, extend


@pytest.mark.parametrize("shape", [(7,), (6, 7), (4, 5, 6)])
@pytest.mark.parametrize("contraction", ["mix_before", "merge_weights"])
@pytest.mark.parametrize("recompute", [False, True])
def test_fft_convolution_matches_direct_and_gradient(shape, contraction, recompute):
    torch.manual_seed(1)
    d = len(shape)
    kernels = torch.randn(3, *shape, dtype=torch.float64)
    phi = torch.fft.rfftn(kernels, dim=tuple(range(1, d + 1)))
    layer = FilterConvolution(2, 3, chunk_size=2, recompute=recompute, contraction=contraction).double()
    x = torch.randn(2, 2, *shape, dtype=torch.float64, requires_grad=True)
    actual = layer(x, phi)
    expected = torch.zeros_like(x)
    for lag in itertools.product(*(range(n) for n in shape)):
        rolled = torch.roll(x, lag, tuple(range(2, d + 2)))
        for k in range(3):
            expected = expected + kernels[(k, *lag)] * torch.einsum('bc...,oc->bo...', rolled, layer.theta[k])
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    loss_weight = torch.randn_like(actual)
    ga = torch.autograd.grad((actual * loss_weight).sum(), (x, layer.theta), retain_graph=True)
    ge = torch.autograd.grad((expected * loss_weight).sum(), (x, layer.theta))
    for a, b in zip(ga, ge):
        torch.testing.assert_close(a, b, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize("rate,shift,h", [(2., .2, .125), (500., -.02, .04), (.04, 0., .01)])
def test_cell_integrals_against_adaptive_quadrature(rate, shift, h):
    for j in range(-4, 5):
        integrand = lambda z: np.sqrt(rate / np.pi) * np.exp(-rate * (z - shift) ** 2) * max(0, 1 - abs(z / h - j))
        exact = quad(integrand, (j - 1) * h, (j + 1) * h, points=[j * h], epsabs=1e-13)[0]
        assert abs(gaussian_tent_weights([j], h, rate, shift)[0] - exact) < 1e-11


def test_zero_extension_has_no_periodic_wrap():
    n = 11
    mixture = GaussianMixture(np.array([9.]), np.array([1.]), np.zeros((1, 1)), "gaussian")
    phi = torch.from_numpy(discretize([mixture], (n,), (1.,), ("zero",)))
    layer = FilterConvolution(1, 1, recompute=False).double()
    layer.theta.data.fill_(1)
    x = torch.zeros(1, 1, n, dtype=torch.float64)
    x[..., 0] = 1
    out = layer(extend(x, ["zero"]), phi)[..., :n].flatten().detach().numpy()
    np.testing.assert_allclose(out, gaussian_tent_weights(np.arange(n), 1 / n, 9.), atol=1e-12)
    assert out[-1] < out[1] / 10


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_budget_real_filters_and_constants(dimension):
    bank, info = hankel_bank(dimension, 20, .25, 4096., quadrature=128)
    assert len(bank) == 20 and info['radial_rank'] == 20 - 2 * dimension
    shape = (8,) * dimension
    phi = discretize(bank, shape, (1.,) * dimension, ('periodic',) * dimension)
    kernels = np.fft.irfftn(phi, s=shape, axes=tuple(range(1, dimension + 1)))
    np.testing.assert_allclose(np.fft.rfftn(kernels, axes=tuple(range(1, dimension + 1))), phi, atol=1e-12)
    for k, mix in enumerate(bank):
        assert np.isclose(phi[(k, *([0] * dimension))], mix.weights.sum(), atol=1e-11)


def test_galerkin_nested_grid_identity():
    # E_coarse = E_fine * replication. Thus A_c = averaging * A_f * replication.
    bank, _ = hankel_bank(1, 8, 1., 32., directional_pairs=2, quadrature=64)
    nc, nf = 13, 39
    pc = torch.from_numpy(discretize(bank, (nc,), (1.,), ('periodic',)))
    pf = torch.from_numpy(discretize(bank, (nf,), (1.,), ('periodic',)))
    layer = FilterConvolution(2, 8, recompute=False).double()
    x = torch.randn(2, 2, nc, dtype=torch.float64)
    coarse = layer(x, pc)
    fine = layer(x.repeat_interleave(3, -1), pf).reshape(2, 2, nc, 3).mean(-1)
    torch.testing.assert_close(coarse, fine, atol=2e-11, rtol=2e-11)


def test_same_checkpoint_transfers_physical_bank(tmp_path):
    settings = dict(in_channels=1, out_channels=3, dimension=2, lengths=[1., 2.], boundaries=['periodic', 'periodic'],
                    rank=12, width=8, quadrature=64, rate_max=128.)
    a, b = SFO(**settings).double(), SFO(**settings).double()
    x = torch.randn(2, 9, 10, 1, dtype=torch.float64)
    torch.save(a.state_dict(), tmp_path / 'state.pt')
    b.load_state_dict(torch.load(tmp_path / 'state.pt', weights_only=True))
    torch.testing.assert_close(a(x), b(x), atol=1e-12, rtol=1e-12)
    assert b(torch.randn(1, 13, 16, 1, dtype=torch.float64)).shape == (1, 13, 16, 3)
    assert a.get_extra_state()['bank'] == b.get_extra_state()['bank']


def test_basic_layer_translation_equivariance():
    bank, _ = hankel_bank(2, 10, 1., 16., quadrature=64)
    phi = torch.from_numpy(discretize(bank, (9, 10), (1., 2.), ('periodic', 'periodic')))
    layer = FilterConvolution(2, 10, recompute=False).double()
    x = torch.randn(1, 2, 9, 10, dtype=torch.float64)
    torch.testing.assert_close(layer(torch.roll(x, (2, -3), (2, 3)), phi),
                               torch.roll(layer(x, phi), (2, -3), (2, 3)), atol=1e-12, rtol=1e-12)


def test_positive_quadrature_convergence():
    a,_=hankel_bank(2,20,.25,4096.,quadrature=64)
    b,_=hankel_bank(2,20,.25,4096.,quadrature=192)
    pa=discretize(a,(31,32),(1.,2.),('periodic','periodic'))
    pb=discretize(b,(31,32),(1.,2.),('periodic','periodic'))
    np.testing.assert_allclose(pa,pb,atol=2e-10,rtol=2e-10)


def test_budget_cannot_silently_skip_physical_scales():
    with pytest.raises(ValueError,match='Need at least'):
        hankel_bank(3,8,1.,4096.)
