from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .filters import GaussianMixture, hankel_bank, discretize


class FilterConvolution(nn.Module):
    """Basic linear SFO: sum_k Theta[k] (psi[k] * x), channel first.

    Filter multipliers contain their cell quadrature weights. No conjugation:
    the convention is convolution, with zero lag at FFT index zero.
    Contraction order changes execution only, not the finite-dimensional map.
    """

    def __init__(self, channels, rank, chunk_size=2, recompute=True, contraction="mix_before"):
        super().__init__()
        self.theta = nn.Parameter(torch.empty(rank, channels, channels))
        nn.init.normal_(self.theta, std=1 / math.sqrt(rank * channels))
        self.chunk_size = int(chunk_size)
        self.recompute = recompute
        if contraction not in ("mix_before", "merge_weights"):
            raise ValueError("Unknown SFO contraction")
        self.contraction = contraction
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")

    @staticmethod
    def _filter_first(xf, theta, phi):
        # Historical reference, retained for paired numerical/timing checks.
        filtered = xf[:, None] * phi[None, :, None]
        re = torch.einsum("bkc...,koc->bo...", filtered.real, theta)
        im = torch.einsum("bkc...,koc->bo...", filtered.imag, theta)
        return torch.complex(re, im)

    @staticmethod
    def _chunk(xf, theta, phi):
        # Fixed scalar multipliers commute with learned channel matrices.
        re = torch.einsum("bc...,koc->bko...", xf.real, theta)
        im = torch.einsum("bc...,koc->bko...", xf.imag, theta)
        pr, pi = phi[None, :, None].real, phi[None, :, None].imag
        return torch.complex((re * pr - im * pi).sum(1),
                             (re * pi + im * pr).sum(1))

    @staticmethod
    def _merge_weights(xf, theta, phi):
        # W(f) = sum_k phi_k(f) Theta_k is shared across the batch. Real
        # products preserve float64 support and the no-conjugation convention.
        batch, channels = xf.shape[:2]
        rank, out_channels = theta.shape[:2]
        flat = theta.reshape(rank, -1)
        wr = (phi.real.reshape(rank, -1).T @ flat).reshape(-1, out_channels, channels)
        wi = (phi.imag.reshape(rank, -1).T @ flat).reshape(-1, out_channels, channels)
        xr = xf.real.flatten(2).permute(2, 0, 1).contiguous()
        xi = xf.imag.flatten(2).permute(2, 0, 1).contiguous()
        yr = torch.bmm(xr, wr.transpose(1, 2)) - torch.bmm(xi, wi.transpose(1, 2))
        yi = torch.bmm(xr, wi.transpose(1, 2)) + torch.bmm(xi, wr.transpose(1, 2))
        return torch.complex(yr, yi).permute(1, 2, 0).reshape(batch, out_channels, *xf.shape[2:])

    def forward(self, x, phi):
        if x.dtype not in (torch.float32, torch.float64):
            raise TypeError("FFT SFO requires float32 or float64; disable autocast around this layer")
        if phi.shape[0] != self.theta.shape[0] or x.shape[1] != self.theta.shape[1]:
            raise ValueError("Filter/channel budget mismatch")
        spatial = tuple(range(2, x.ndim))
        xf = torch.fft.rfftn(x, dim=spatial)
        phi = phi.to(device=x.device, dtype=xf.dtype)
        sf = torch.zeros_like(xf)
        contract = self._merge_weights if self.contraction == "merge_weights" else self._chunk
        for start in range(0, len(phi), self.chunk_size):
            args = (xf, self.theta[start:start + self.chunk_size], phi[start:start + self.chunk_size])
            if self.recompute and self.training and torch.is_grad_enabled():
                value = checkpoint(contract, *args, use_reentrant=False)
            else:
                value = contract(*args)
            sf = sf + value
        return torch.fft.irfftn(sf, s=x.shape[2:], dim=spatial)


def extend(x, boundaries):
    for axis, bc in enumerate(boundaries, start=2):
        if bc == "zero":
            x = torch.cat((x, torch.zeros_like(x)), dim=axis)
        elif bc in ("even", "odd"):
            x = torch.cat((x, x.flip(axis) * (1 if bc == "even" else -1)), dim=axis)
        elif bc != "periodic":
            raise ValueError(f"Unknown computational boundary {bc}")
    return x


class SFOBlock(nn.Module):
    def __init__(self, channels, rank, chunk_size, recompute, contraction):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.convolution = FilterConvolution(channels, rank, chunk_size, recompute, contraction)
        self.mlp = nn.Sequential(nn.Linear(channels, 2 * channels), nn.GELU(),
                                 nn.Linear(2 * channels, channels))

    def forward(self, x, phi, boundaries):
        shape = x.shape[2:]
        z = self.norm(x.movedim(1, -1)).movedim(-1, 1)
        z = self.convolution(extend(z, boundaries), phi)
        z = z[(slice(None), slice(None), *(slice(0, n) for n in shape))]
        return x + self.mlp(z.movedim(1, -1)).movedim(-1, 1)


class SFO(nn.Module):
    """Four-layer (configurable) SFO, channel-last input and output.

    Output time and variable dimensions are flattened in time-major order by
    the dataset adapter. One shared fixed bank serves every operator block.
    Domain lengths and rate range are physical configuration, not inferred
    afresh on resolution transfer. Coordinates are supplied by the loader.
    """
    def __init__(self, in_channels, out_channels, dimension, lengths, boundaries,
                 rank=20, width=64, depth=4, rate_min=1., rate_max=4096.,
                 directional_pairs=2, quadrature=192, chunk_size=2, recompute=True,
                 lift_norm="group", bank_mode="dyadic", contraction="mix_before"):
        super().__init__()
        self.dimension = dimension
        self.lengths = tuple(lengths)
        self.boundaries = tuple(boundaries)
        if not len(lengths) == len(boundaries) == dimension:
            raise ValueError("Invalid physical domain configuration")
        bank, info = hankel_bank(dimension, rank, rate_min, rate_max,
                                 directional_pairs, quadrature, bank_mode=bank_mode)
        self._bank = bank
        self.filter_info = info
        self._spectra = {}
        self.lift = nn.Linear(in_channels + dimension, width)
        groups = 8
        while width % groups:
            groups -= 1
        self.lift_norm = nn.GroupNorm(groups, width) if lift_norm == "group" else nn.Identity()
        self.blocks = nn.ModuleList([SFOBlock(width, rank, chunk_size, recompute, contraction) for _ in range(depth)])
        self.head = nn.Linear(width, out_channels)

    def get_extra_state(self):
        return {"version": 1, "lengths": self.lengths, "boundaries": self.boundaries,
                "filter_info": self.filter_info,
                "bank": [{"rates": k.rates.tolist(), "weights": k.weights.tolist(),
                          "shifts": k.shifts.tolist(), "name": k.name} for k in self._bank]}

    def set_extra_state(self, state):
        if state["version"] != 1 or tuple(state["lengths"]) != self.lengths or tuple(state["boundaries"]) != self.boundaries:
            raise ValueError("Checkpoint physical domain/bank version mismatch")
        self._bank = [GaussianMixture(np.array(k["rates"]), np.array(k["weights"]),
                                      np.array(k["shifts"]), k["name"]) for k in state["bank"]]
        self.filter_info = state["filter_info"]
        self._spectra.clear()

    def _apply(self, fn, recurse=True):
        self._spectra.clear()
        return super()._apply(fn, recurse)

    def spectrum(self, shape, device, dtype):
        key = (tuple(shape), str(device), dtype)
        if key not in self._spectra:
            values = discretize(self._bank, shape, self.lengths, self.boundaries)
            # Cache only the current resolution/device, not an unbounded set.
            self._spectra.clear()
            self._spectra[key] = torch.as_tensor(values, device=device,
                                                dtype=torch.complex128 if dtype == torch.float64 else torch.complex64)
        return self._spectra[key]

    def forward(self, x, coordinates=None):
        if x.ndim != self.dimension + 2:
            raise ValueError("Expected (batch, spatial..., channels)")
        shape = x.shape[1:-1]
        if coordinates is None:
            axes = [(torch.arange(n, dtype=x.dtype, device=x.device) + .5) * length / n
                    for n, length in zip(shape, self.lengths)]
            coordinates = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)
        coordinates = coordinates.to(x)
        if coordinates.ndim == x.ndim - 1:
            coordinates = coordinates.unsqueeze(0).expand(x.shape[0], *coordinates.shape)
        if coordinates.shape != (*x.shape[:-1], self.dimension):
            raise ValueError("Coordinate shape mismatch")
        z = self.lift(torch.cat((x, coordinates), -1)).movedim(-1, 1)
        z = self.lift_norm(z)
        phi = self.spectrum(shape, x.device, x.dtype)
        for block in self.blocks:
            z = block(z, phi, self.boundaries)
        return self.head(z.movedim(1, -1))
