import math
import os
from pathlib import Path
from typing import Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import hilbert


# =========================================================
# 1) STU basis in frequency domain
# =========================================================

@torch.no_grad()
def build_stu_basis_rfft(
    filter_len: int,
    k: int,
    basis: str = "hilbert",
    cache_dir: str | Path = "./basis_cache",
) -> torch.Tensor:
    """
    Build top-K eigenvectors of the Hilbert matrix in the frequency domain.

    Returns
    -------
    Phi_f : (K, T_r) complex64
        RFFT of the selected eigenvectors, where T_r = filter_len//2 + 1.
    """
    L = int(filter_len)
    assert 1 <= k <= L
    basis = basis.lower()
    assert basis == "hilbert"

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{basis}_rfft_L{L}.pt"

    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        w = payload["eigvals"]
        V_f = payload["eigvecs_rfft"]
        T_r = L // 2 + 1
        assert isinstance(w, torch.Tensor) and w.ndim == 1 and w.numel() == L
        assert isinstance(V_f, torch.Tensor) and V_f.shape == (L, T_r)
    else:
        Z = torch.tensor(hilbert(L), dtype=torch.float64)
        w, V = torch.linalg.eigh(Z)           # ascending λ
        V_t = V.T                             # (L, L)
        V_f = torch.fft.rfft(V_t, n=L, dim=-1)  # (L, T_r)
        payload = {
            "eigvals": w.cpu(),
            "eigvecs_rfft": V_f.to(torch.complex64).cpu()
        }
        torch.save(payload, cache_path)

    idx = torch.argsort(w, descending=True)[:k]
    Phi_f = V_f[idx]  # (K, T_r)
    return Phi_f.to(torch.complex64)


# =========================================================
# 2) Core STU spatial operator
# =========================================================

class ChannelMatrixBank(nn.Module):
    """
    Per-mode channel mixing:
      for each mode k, W_k ∈ R^{C×C}.

    Forward:
      U: (B, C, K, T) -> Y: (B, C, K, T)
    """
    def __init__(self, C: int, K: int):
        super().__init__()
        self.C = int(C)
        self.K = int(K)
        self.weight = nn.Parameter(torch.empty(self.K, self.C, self.C))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, U: torch.Tensor) -> torch.Tensor:
        B, Cin, K, T = U.shape
        assert Cin == self.C and K == self.K
        W = self.weight
        if U.dtype != W.dtype:
            U = U.to(W.dtype)
        # b c k t , k o c -> b o k t
        return torch.einsum("bckt,koc->bokt", U, W)


class STULayerC(nn.Module):
    """
    Single STU layer on a 2D ring (circular conv via FFT).

    Input / Output:
      x: (B, C, T)
    """
    def __init__(self, C: int, T: int, Phi_f: torch.Tensor):
        super().__init__()
        assert Phi_f.ndim == 2
        K, T_r = Phi_f.shape

        self.C = int(C)
        self.T = int(T)
        self.K = int(K)
        self.T_r = int(T_r)

        # complex basis in frequency domain
        self.register_buffer("Phi_f", Phi_f.clone())

        # learnable mixing per mode
        self.W = ChannelMatrixBank(C=self.C, K=self.K)

        # gated linear unit on the aggregated signal
        self.glu_val = nn.Conv2d(self.C, self.C, kernel_size=1)
        self.glu_gate = nn.Conv2d(self.C, self.C, kernel_size=1)

        # simple per-position normalization
        self.norm = nn.LayerNorm(self.C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, T)
        """
        B, C, T = x.shape
        assert C == self.C and T == self.T

        if x.dtype != torch.float32:
            x = x.to(torch.float32)

        # LayerNorm over channels, keep shape (B, C, T)
        z = self.norm(x.transpose(1, 2)).transpose(1, 2)

        # RFFT over time dimension
        Xf = torch.fft.rfft(z, dim=-1)  # (B, C, T_r)

        # Project onto K modes with Phi_f:
        #   Xf (B, C, 1, T_r) * Phi_f^* (1, 1, K, T_r)
        Uf = Xf.unsqueeze(2) * self.Phi_f.conj().unsqueeze(0).unsqueeze(0)  # (B, C, K, T_r)

        # Back to time domain (circular)
        U = torch.fft.irfft(Uf, n=self.T, dim=-1)  # (B, C, K, T)

        # Per-mode channel mixing
        U_mix = self.W(U)  # (B, C, K, T)

        # Aggregate over modes
        S = U_mix.sum(dim=2)  # (B, C, T)

        # GLU
        V = self.glu_val(S)
        G = torch.sigmoid(self.glu_gate(S))
        out = V * G

        # Residual
        return x + out


# =========================================================
# 3) Local lifting + positional embedding
# =========================================================

def _make_activation(name: Optional[str]) -> nn.Module:
    if name is None or name.lower() == "gelu":
        return nn.GELU()
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "silu":
        return nn.SiLU(inplace=True)
    if name == "tanh":
        return nn.Tanh()
    if name == "identity":
        return nn.Identity()
    raise ValueError(f"Unknown activation: {name}")


def local_patchify_1d(x: torch.Tensor, kernel_size: int = 1, dilation: int = 1) -> torch.Tensor:
    """
    Build local 1D patches by circularly shifting the signal.

    x: (B, C_in, T)
    Returns: (B, C_in * kernel_size, T)
    """
    assert x.dim() == 3
    assert kernel_size >= 1 and kernel_size % 2 == 1
    assert dilation >= 1

    if kernel_size == 1:
        return x

    B, Cin, T = x.shape
    half = kernel_size // 2
    patches = []
    for i in range(-half, half + 1):
        shift = i * dilation
        patches.append(torch.roll(x, shifts=shift, dims=-1))
    return torch.cat(patches, dim=1)


class LocalLift1D(nn.Module):
    """
    Local lifting from (B, C_in, T) → (B, C_out, T).

    kind = "linear": Conv1d with circular padding and kernel_size k
    kind = "mlp":    patchify (neighbors) + 1×1 conv MLP over channels
    """
    def __init__(
        self,
        c_in: int,
        c_out: int,
        kind: str = "linear",
        kernel_size: int = 1,
        dilation: int = 1,
        hidden: Optional[List[int]] = None,
        act: str = "gelu",
        dropout: float = 0.0,
        norm: Optional[str] = None,  # "layer" | "group" | None
    ):
        super().__init__()
        assert c_in > 0 and c_out > 0
        assert kernel_size >= 1 and kernel_size % 2 == 1
        assert dilation >= 1

        kind = kind.lower()
        assert kind in {"linear", "mlp"}
        self.kind = kind
        self.c_in = c_in
        self.c_out = c_out
        self.kernel_size = kernel_size
        self.dilation = dilation

        if kind == "linear":
            padding = dilation * (kernel_size - 1) // 2
            self.net = nn.Conv1d(
                in_channels=c_in,
                out_channels=c_out,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=padding,
                padding_mode="circular",
                bias=True,
            )
        else:
            mlp_in = c_in * kernel_size
            if hidden is None or len(hidden) == 0:
                hidden = [max(c_out, mlp_in)]
            dims = [mlp_in] + list(hidden) + [c_out]
            layers: List[nn.Module] = []
            for i in range(len(dims) - 1):
                layers.append(nn.Conv1d(dims[i], dims[i+1], kernel_size=1, bias=True))
                if i < len(dims) - 2:
                    layers.append(_make_activation(act))
                    if dropout and dropout > 0.0:
                        layers.append(nn.Dropout(p=dropout))
            self.net = nn.Sequential(*layers)

        if norm is None:
            self.norm = nn.Identity()
        elif norm.lower() == "layer":
            self.norm = nn.GroupNorm(num_groups=1, num_channels=c_out, affine=True)
        elif norm.lower() == "group":
            # choose a divisor of c_out
            num_groups = 8
            while c_out % num_groups != 0 and num_groups > 1:
                num_groups //= 2
            self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=c_out, affine=True)
        else:
            raise ValueError(f"Unknown norm: {norm}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "linear":
            y = self.net(x)
        else:
            patches = local_patchify_1d(x, self.kernel_size, self.dilation)
            y = self.net(patches)
        return self.norm(y)


class PositionalEmbedding1D(nn.Module):
    """
    Optional positional embedding in 1D.

    kind = "grid": append normalized coordinate channel in [-1,1]
    kind = None: identity
    """
    def __init__(self, kind: Optional[str] = "grid"):
        super().__init__()
        self.kind = None if kind is None else str(kind).lower()
        assert self.kind in {None, "grid"}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        if self.kind is None:
            return x
        B, C, T = x.shape
        device, dtype = x.device, x.dtype
        coords = torch.linspace(0, 1.0, T, device=device, dtype=dtype) # cordsnstart at 0
        coords = coords.expand(B, 1, T)
        return torch.cat([x, coords], dim=1)


# =========================================================
# 4) Stacked spatial-only STU for 1D
# =========================================================

class StackedSTU1D_SpatialOnly(nn.Module):
    """
    Spatial-only STU stack.

    I/O:
      forward(a): a (B, C_in, T) -> (B, C_out, T)
      or
      forward(a): a (B, grid_size, in_dim) after adapter
    """
    def __init__(
        self,
        G_x: int,
        G_y: int,
        in_ch: int,
        out_ch: int,
        *,
        C: int = 64,
        depth_space: int = 4,
        k_space: int = 8,
        basis_cache: str | Path = "./basis_cache",
        pos_embed_cfg: Optional[dict] = None,
        lift_cfg: Optional[dict] = None,
    ):
        super().__init__()
        self.G_x = int(G_x)
        self.G_y = int(G_y)
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.C = int(C)
        self.depth_space = int(depth_space)
        self.k_space = int(k_space)

        # Positional embedding
        pe_kind = None if pos_embed_cfg is None else pos_embed_cfg.get("kind", "grid")
        self.pos_embed = PositionalEmbedding1D(kind=pe_kind)
        pe_extra = 0 if pe_kind in (None, "none") else 1

        # Lifting
        lift_cfg = lift_cfg or {}
        self.lift = LocalLift1D(
            c_in=self.in_ch + pe_extra,
            c_out=self.C,
            kind=lift_cfg.get("kind", "linear"),
            kernel_size=lift_cfg.get("kernel_size", 1),
            dilation=lift_cfg.get("dilation", 1),
            hidden=lift_cfg.get("hidden"),
            act=lift_cfg.get("act", "gelu"),
            dropout=lift_cfg.get("dropout", 0.0),
            norm=lift_cfg.get("norm", None),
        )

        # STU layers over spatial dimension
        Phi_x = build_stu_basis_rfft(
            filter_len=self.T,
            k=self.k_space,
            basis="hilbert",
            cache_dir=basis_cache,
        )
        self.layers = nn.ModuleList([
            STULayerC(C=self.C, T=self.T, Phi_f=Phi_x) for _ in range(self.depth_space)
        ])

        # Projection to output channels
        self.head = nn.Conv1d(self.C, self.out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Accept either:
          - x: (B, C_in, G_x, G_y)
        """

        assert x.dim() == 4, f"Expected 4D input, got {x.shape}"
        B, C, G_x, G_y = x.shape
        assert C == self.in_ch and G_x == self.G_x and G_y == self.G_y, f"Expected (B,{self.in_ch},{self.G_x},{self.G_y}), got {x.shape}"

        h = self.pos_embed(x)
        h = self.lift(h)
        for layer in self.layers:
            h = layer(h)
        y = self.head(h)
        return y  # (B, C_out, G_x, G_y)


# =========================================================
# 5) Wrapper with SVD1d-like API
# =========================================================

class STU1d(nn.Module):
    """
    Wrapper that mimics the SVD1d constructor so it can be used
    with the existing build_and_train_model() pipeline.

    Parameters match SVD1d.__init__ (extra ones are mostly ignored):

      in_channel    : input channel dimension (matches in_dim in DS code)
      num_eigenfunc : mapped to k_space (number of STU modes)
      H             : ignored here (kept for interface compatibility)
      N_H           : ignored (number of basis functions in SVD setting)
      lifting_dim   : latent width C
      grid_range    : (not used inside STU; kept for logging)
      grid_size     : spatial grid length T
      kernel_layers : number of stacked STU layers
      out_dim       : output channel dimension
      mlp_type      : ignored (SVD-specific)
      device        : device string, just stored; actual .to(device) is done outside
    """
    def __init__(
        self,
        in_channel: int,
        num_eigenfunc: int,
        H: int,
        N_H: int,
        lifting_dim: int,
        grid_range: float,
        grid_size: int,
        kernel_layers: int = 4,
        out_dim: int = 0,
        mlp_type=None,
        device: str = "cuda",
    ):
        super().__init__()
        self.in_channel = int(in_channel)
        self.out_dim = int(out_dim) if out_dim > 0 else 1
        self.grid_size = int(grid_size)
        self.num_eigenfunc = int(num_eigenfunc)
        self.H = int(H)
        self.N_H = int(N_H)
        self.lifting_dim = int(lifting_dim)
        self.grid_range = float(grid_range)
        self.device_str = device

        # Reasonable defaults tying SVD hyper-params to STU:
        C = lifting_dim              # latent width
        depth_space = kernel_layers  # number of STU layers
        k_space = num_eigenfunc      # number of spatial modes

        basis_cache = os.path.join(
            os.path.dirname(__file__),
            "basis_cache"
        )

        self.core = StackedSTU1D_SpatialOnly(
            T=self.grid_size,
            in_ch=self.in_channel,
            out_ch=self.out_dim,
            C=C,
            depth_space=depth_space,
            k_space=k_space,
            basis_cache=basis_cache,
            pos_embed_cfg={"kind": "grid"},
            lift_cfg={
                "kind": "mlp",
                "kernel_size": 5,
                "hidden": [C, C],
                "norm": "group",
            },
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x comes from the DS pipeline as:
            (batch, grid_size, in_dim == in_channel)

        We convert to (B, C_in, T), apply STU, and convert back:
            out: (batch, grid_size, out_dim)
        """
        assert x.ndim == 4, f"Expected (B, grid_size_x, grid_size_y, in_dim), got {x.shape}"
        B, G_x, G_y, Cin = x.shape
        assert G_x == self.grid_size, f"grid_size mismatch: {G_x} vs {self.grid_size[0]}"
        assert G_y == self.grid_size, f"grid_size mismatch: {G_y} vs {self.grid_size[1]}"
        assert Cin == self.in_channel, f"in_channel mismatch: {Cin} vs {self.in_channel}"

        x_perm = x.permute(0, 3, 1, 2).contiguous()  # (B, C_in, G_x, G_y)
        y = self.core(x_perm)                     # (B, C_out, G_x, G_y)
        y = y.permute(0, 2, 3, 1).contiguous()       # (B, , G_x, G_y, C_out) == (B, grid_size, out_dim)
        return y
