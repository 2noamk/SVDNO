import math
import os
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import hilbert


# =========================================================
# 1) STU basis in frequency domain
#    (reuse the 1D Hilbert basis and build a separable 2D basis)
# =========================================================


@torch.no_grad()
def build_stu_basis_rfft_1d(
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
        w, V = torch.linalg.eigh(Z)               # ascending λ
        V_t = V.T                                 # (L, L)
        V_f = torch.fft.rfft(V_t, n=L, dim=-1)    # (L, T_r)
        payload = {
            "eigvals": w.cpu(),
            "eigvecs_rfft": V_f.to(torch.complex64).cpu(),
        }
        torch.save(payload, cache_path)

    idx = torch.argsort(w, descending=True)[:k]
    Phi_f = V_f[idx]  # (K, T_r)
    return Phi_f.to(torch.complex64)


@torch.no_grad()
def build_stu_basis_rfft_2d(
    H: int,
    W: int,
    kx: int,
    ky: int,
    basis: str = "hilbert",
    cache_dir: str | Path = "./basis_cache",
) -> torch.Tensor:
    """
    Build a separable 2D STU basis on an H×W grid in the frequency domain.

    We first build 1D Hilbert bases along each axis (spatial domain),
    then form outer products to get 2D eigenfunctions phi_{i,j}(x,y),
    and finally take a 2D real FFT.

    Returns
    -------
    Phi_f : (K, H, W_r) complex64
        2D RFFT of the selected eigenfunctions, where K = kx*ky,
        and W_r = W//2 + 1.
    """
    H = int(H)
    W = int(W)
    kx = int(kx)
    ky = int(ky)
    assert H > 0 and W > 0
    assert kx >= 1 and kx <= H
    assert ky >= 1 and ky <= W

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{basis}_rfft2d_H{H}_W{W}_kx{kx}_ky{ky}.pt"

    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        Phi_f = payload["eigfuncs_rfft2d"]
        return Phi_f.to(torch.complex64)

    # Build 1D Hilbert eigenvectors in spatial domain for each axis
    Zx = torch.tensor(hilbert(H), dtype=torch.float64)
    wx, Vx = torch.linalg.eigh(Zx)   # (H,), (H,H)
    idx_x = torch.argsort(wx, descending=True)[:kx]
    Vx_top = Vx.T[idx_x]            # (kx, H)

    Zy = torch.tensor(hilbert(W), dtype=torch.float64)
    wy, Vy = torch.linalg.eigh(Zy)  # (W,), (W,W)
    idx_y = torch.argsort(wy, descending=True)[:ky]
    Vy_top = Vy.T[idx_y]            # (ky, W)

    # Build separable 2D basis functions and take rfft2
    W_r = W // 2 + 1
    K = kx * ky
    Phi_f = torch.empty((K, H, W_r), dtype=torch.complex64)

    k_idx = 0
    for i in range(kx):
        for j in range(ky):
            phi_x = Vx_top[i]  # (H,)
            phi_y = Vy_top[j]  # (W,)
            phi_2d = torch.outer(phi_x, phi_y)  # (H, W)
            phi_f_2d = torch.fft.rfft2(phi_2d, s=(H, W))  # (H, W_r)
            Phi_f[k_idx] = phi_f_2d.to(torch.complex64)
            k_idx += 1

    payload = {
        "eigfuncs_rfft2d": Phi_f.cpu(),
        "H": H,
        "W": W,
        "kx": kx,
        "ky": ky,
    }
    torch.save(payload, cache_path)
    return Phi_f.to(torch.complex64)


# =========================================================
# 2) Core STU spatial operator (2D)
# =========================================================


class ChannelMatrixBank2D(nn.Module):
    """
    Per-mode channel mixing in 2D:
      for each mode k, W_k ∈ R^{C×C}.

    Forward:
      U: (B, C, K, H, W) -> Y: (B, C, K, H, W)
    """
    def __init__(self, C: int, K: int):
        super().__init__()
        self.C = int(C)
        self.K = int(K)
        self.weight = nn.Parameter(torch.empty(self.K, self.C, self.C))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, U: torch.Tensor) -> torch.Tensor:
        B, Cin, K, H, W = U.shape
        assert Cin == self.C and K == self.K
        W_param = self.weight
        if U.dtype != W_param.dtype:
            U = U.to(W_param.dtype)
        # b c k h w , k o c -> b o k h w
        return torch.einsum("bckhw,koc->bokhw", U, W_param)


class STULayerC2D(nn.Module):
    """
    Single STU layer on a 2D torus (circular conv via 2D FFT).

    Input / Output:
      x: (B, C, H, W)
    """
    def __init__(self, C: int, H: int, W: int, Phi_f: torch.Tensor):
        super().__init__()
        assert Phi_f.ndim == 3, "Phi_f must be (K, H, W_r)"
        K, H_r, W_r = Phi_f.shape
        assert H_r == H, f"H mismatch: {H_r} vs {H}"

        self.C = int(C)
        self.H = int(H)
        self.W = int(W)
        self.K = int(K)
        self.W_r = int(W_r)

        # complex basis in frequency domain
        self.register_buffer("Phi_f", Phi_f.clone())

        # learnable mixing per mode
        self.W_modes = ChannelMatrixBank2D(C=self.C, K=self.K)

        # gated linear unit on the aggregated signal
        self.glu_val = nn.Conv2d(self.C, self.C, kernel_size=1)
        self.glu_gate = nn.Conv2d(self.C, self.C, kernel_size=1)

        # simple per-position normalization over channels
        self.norm = nn.LayerNorm(self.C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)
        """
        B, C, H, W = x.shape
        assert C == self.C and H == self.H and W == self.W

        if x.dtype != torch.float32:
            x = x.to(torch.float32)

        # LayerNorm over channels, keep shape (B, C, H, W)
        z = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)  # (B, C, H, W)

        # 2D RFFT over spatial dimensions
        Xf = torch.fft.rfft2(z, dim=(-2, -1))  # (B, C, H, W_r)

        # Project onto K modes with Phi_f:
        #   Xf (B, C, 1, H, W_r) * Phi_f^* (1, 1, K, H, W_r)
        Uf = Xf.unsqueeze(2) * self.Phi_f.conj().unsqueeze(0).unsqueeze(0)  # (B, C, K, H, W_r)

        # Back to spatial domain (circular) via inverse rfft2
        U = torch.fft.irfft2(Uf, s=(self.H, self.W), dim=(-2, -1))  # (B, C, K, H, W)

        # Per-mode channel mixing
        U_mix = self.W_modes(U)  # (B, C, K, H, W)

        # Aggregate over modes
        S = U_mix.sum(dim=2)  # (B, C, H, W)

        # GLU
        V = self.glu_val(S)
        G = torch.sigmoid(self.glu_gate(S))
        out = V * G

        # Residual
        return x + out


# =========================================================
# 3) Local lifting + positional embedding (2D)
# =========================================================


def local_patchify_2d(x: torch.Tensor, kernel_size: int = 1, dilation: int = 1) -> torch.Tensor:
    """
    Build local 2D patches by circularly shifting the signal.

    x: (B, C_in, H, W)
    Returns: (B, C_in * kernel_size^2, H, W)
    """
    assert x.dim() == 4
    assert kernel_size >= 1 and kernel_size % 2 == 1
    assert dilation >= 1

    if kernel_size == 1:
        return x

    B, C, H, W = x.shape
    radius = kernel_size // 2
    shifts: List[Tuple[int, int]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifts.append((dy * dilation, dx * dilation))

    patches = []
    for (dy, dx) in shifts:
        patches.append(torch.roll(x, shifts=(dy, dx), dims=(-2, -1)))
    return torch.cat(patches, dim=1)  # (B, C * kernel_size^2, H, W)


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


class LocalLift2D(nn.Module):
    """
    Local lifting from (B, C_in, H, W) → (B, C_out, H, W).

    kind = "linear": Conv2d with circular padding and kernel_size k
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
        kind = kind.lower()
        assert kind in {"linear", "mlp"}
        self.kind = kind
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)

        if kind == "linear":
            padding = dilation * (kernel_size - 1) // 2
            self.net = nn.Conv2d(
                in_channels=c_in,
                out_channels=c_out,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=padding,
                padding_mode="circular",
                bias=True,
            )
        else:
            mlp_in = c_in * kernel_size * kernel_size
            if hidden is None or len(hidden) == 0:
                hidden = [max(c_out, mlp_in)]
            dims = [mlp_in] + list(hidden) + [c_out]
            layers: List[nn.Module] = []
            for i in range(len(dims) - 1):
                layers.append(nn.Conv2d(dims[i], dims[i+1], kernel_size=1, bias=True))
                if i < len(dims) - 2:
                    layers.append(_make_activation(act))
                    if dropout and dropout > 0.0:
                        layers.append(nn.Dropout(p=dropout))
            self.net = nn.Sequential(*layers)

        if norm is None:
            self.norm = nn.Identity()
        elif norm.lower() == "layer":
            # LayerNorm over channels -> GroupNorm with 1 group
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
            patches = local_patchify_2d(x, self.kernel_size, self.dilation)
            y = self.net(patches)
        return self.norm(y)


class PositionalEmbedding2D(nn.Module):
    """
    Optional positional embedding in 2D.

    kind = "grid": append two normalized coordinate channels in [0,1]
    kind = None: identity
    """
    def __init__(self, kind: Optional[str] = "grid"):
        super().__init__()
        self.kind = None if kind is None else str(kind).lower()
        assert self.kind in {None, "grid"}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        if self.kind is None:
            return x
        B, C, H, W = x.shape
        device, dtype = x.device, x.dtype
        ys = torch.linspace(0, 1.0, H, device=device, dtype=dtype)
        xs = torch.linspace(0, 1.0, W, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)
        yy = yy.expand(B, 1, H, W)
        xx = xx.expand(B, 1, H, W)
        return torch.cat([x, yy, xx], dim=1)


# =========================================================
# 4) Stacked spatial-only STU for 2D
# =========================================================


class StackedSTU2D_SpatialOnly(nn.Module):
    """
    Spatial-only STU stack for 2D inputs.

    I/O:
      forward(a): a (B, C_in, H, W) -> (B, C_out, H, W)
      or
      forward(a): a (B, n_hist, C_in, H, W) (will use last frame)
    """
    def __init__(
        self,
        H: int,
        W: int,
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
        self.H = int(H)
        self.W = int(W)
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.C = int(C)
        self.depth_space = int(depth_space)
        self.k_space = int(k_space)

        # Positional embedding
        pe_kind = None if pos_embed_cfg is None else pos_embed_cfg.get("kind", "grid")
        self.pos_embed = PositionalEmbedding2D(kind=pe_kind)
        pe_extra = 0 if pe_kind in (None, "none") else 2  # (y,x)

        # Lifting
        lift_cfg = lift_cfg or {}
        self.lift = LocalLift2D(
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

        # STU basis in 2D frequency domain.
        # We approximate k_space ≈ kx*ky using a square grid.
        k_side = max(1, int(math.sqrt(self.k_space)))
        kx = ky = k_side
        Phi_x = build_stu_basis_rfft_2d(
            H=self.H,
            W=self.W,
            kx=kx,
            ky=ky,
            basis="hilbert",
            cache_dir=basis_cache,
        )
        K_eff = Phi_x.shape[0]
        if K_eff != self.k_space:
            # not fatal; just record the effective number of modes
            self.k_space = K_eff

        self.layers = nn.ModuleList([
            STULayerC2D(C=self.C, H=self.H, W=self.W, Phi_f=Phi_x)
            for _ in range(self.depth_space)
        ])

        # Projection to output channels
        self.head = nn.Conv2d(self.C, self.out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Accept either:
          - x: (B, C_in, H, W)
          - x: (B, n_hist, C_in, H, W)    (will use last frame)
        """
        if x.dim() == 5:
            # (B, n_hist, C_in, H, W) -> last frame
            x = x[:, -1]  # (B, C_in, H, W)

        assert x.dim() == 4, f"Expected 4D input, got {x.shape}"
        B, C, H, W = x.shape
        assert C == self.in_ch and H == self.H and W == self.W, \
            f"Expected (B,{self.in_ch},{self.H},{self.W}), got {x.shape}"

        h = self.pos_embed(x)
        h = self.lift(h)
        for layer in self.layers:
            h = layer(h)
        y = self.head(h)
        return y  # (B, C_out, H, W)


# =========================================================
# 5) Wrapper with FNO2d-like API
# =========================================================


class STU2d(nn.Module):
    """
    Wrapper that mimics the FNO2d constructor so it can be used
    as a drop-in replacement in PDEBench-style code.

    Parameters
    ----------
    in_channels : int
        Input channel dimension (e.g., history steps + coordinates).
    out_channels : int
        Output channel dimension.
    modes1, modes2 : int
        Not used directly as Fourier modes here; we only use
        modes1 * modes2 as a proxy for k_space (number of STU modes).
    width : int
        Latent channel dimension C.
    initial_step : int
        Kept for interface compatibility (ignored here).
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int = 12,
        modes2: int = 12,
        width: int = 64,
        initial_step: int = 10,
        H: Optional[int] = None,
        W: Optional[int] = None,
        basis_cache: str | Path = "./basis_cache",
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        self.width = int(width)
        self.initial_step = int(initial_step)
        self.basis_cache = basis_cache

        # H, W may not be known at construction time, so we lazily
        # initialize the core on the first forward call.
        self._H = None if H is None else int(H)
        self._W = None if W is None else int(W)
        self.core: Optional[StackedSTU2D_SpatialOnly] = None

    def _build_core(self, H: int, W: int, device: torch.device):
        k_space = max(1, self.modes1 * self.modes2) # What is K space??
        self.core = StackedSTU2D_SpatialOnly(
            H=H,
            W=W,
            in_ch=self.in_channels,
            out_ch=self.out_channels,
            C=self.width,
            depth_space=4,  # same as FNO2d (4 spectral layers)
            k_space=k_space, 
            basis_cache=self.basis_cache,
            pos_embed_cfg={"kind": "grid"},
            lift_cfg={
                "kind": "linear",
                "kernel_size": 5,
                "dilation": 1,
                "hidden": [self.width, self.width],
                "act": "gelu",
                "dropout": 0.0,
                "norm": "group",
            },
        )
        self.core.to(device)

    def forward(self, x: torch.Tensor, grid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (B, H, W, C_in)
           Same as FNO2d (solution history + optional coordinates).
        grid: ignored; we provide our own positional encoding.

        Returns
        -------
        y: (B, H, W, C_out)
        """
        assert x.dim() == 4, f"Expected (B,H,W,C_in), got {x.shape}"
        B, H, W, Cin = x.shape
        assert Cin == self.in_channels, f"in_channels mismatch: {Cin} vs {self.in_channels}"

        if self.core is None:
            self._build_core(H, W, x.device)

        # Reorder to (B, C_in, H, W)
        x_ch_first = x.permute(0, 3, 1, 2).contiguous()
        y = self.core(x_ch_first)  # (B, C_out, H, W)
        # Back to (B, H, W, C_out)
        return y.permute(0, 2, 3, 1).contiguous()

