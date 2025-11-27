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
def build_stu_basis_rfft_2d(
    G_x: int,
    G_y: int,
    kx: int,
    ky: int,
    basis: str = "hilbert",
    cache_dir: str | Path = "./basis_cache",
) -> torch.Tensor:
    """
    Build a separable 2D STU basis on an G_x×G_y grid in the frequency domain.

    We first build 1D Hilbert bases along each axis (spatial domain),
    then form outer products to get 2D eigenfunctions phi_{i,j}(x,y),
    and finally take a 2D real FFT.

    Returns
    -------
    Phi_f : (K, G_x, G_y_r) complex64
        2D RFFT of the selected eigenfunctions, where K = kx*ky,
        and G_y_r = G_y//2 + 1.
    """
    G_x = int(G_x)
    G_y = int(G_y)
    kx = int(kx)
    ky = int(ky)
    assert G_x > 0 and G_y > 0
    assert kx >= 1 and kx <= G_x
    assert ky >= 1 and ky <=G_y

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{basis}_rfft2d_G_x{G_x}_G_y{G_y}_kx{kx}_ky{ky}.pt"

    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        Phi_f = payload["eigfuncs_rfft2d"]
        return Phi_f.to(torch.complex64)

    # Build 1D Hilbert eigenvectors in spatial domain for each axis
    Zx = torch.tensor(hilbert(G_x), dtype=torch.float64)
    wx, Vx = torch.linalg.eigh(Zx)   # (G_x,), (G_x,G_x)
    idx_x = torch.argsort(wx, descending=True)[:kx]
    Vx_top = Vx.T[idx_x]            # (kx, G_x)

    Zy = torch.tensor(hilbert(G_y), dtype=torch.float64)
    wy, Vy = torch.linalg.eigh(Zy)  # (G_y,), (G_y,G_y)
    idx_y = torch.argsort(wy, descending=True)[:ky]
    Vy_top = Vy.T[idx_y]            # (ky, G_y)

    # Build separable 2D basis functions and take rfft2
    G_y_r = G_y // 2 + 1
    K = kx * ky
    Phi_f = torch.empty((K, G_x, G_y_r), dtype=torch.complex64)

    k_idx = 0
    for i in range(kx):
        for j in range(ky):
            phi_x = Vx_top[i]  # (G_x,)
            phi_y = Vy_top[j]  # (G_y,)
            phi_2d = torch.outer(phi_x, phi_y)  # (G_x, G_y)
            phi_f_2d = torch.fft.rfft2(phi_2d, s=(G_x, G_y))  # (G_x, G_y_r)
            Phi_f[k_idx] = phi_f_2d.to(torch.complex64)
            k_idx += 1

    payload = {
        "eigfuncs_rfft2d": Phi_f.cpu(),
        "G_x": G_x,
        "G_y": G_y,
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
      U: (B, C, K, G_x, G_y) -> Y: (B, C, K, G_x, G_y)
    """
    def __init__(self, C: int, K: int):
        super().__init__()
        self.C = int(C)
        self.K = int(K)
        self.weight = nn.Parameter(torch.empty(self.K, self.C, self.C))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, U: torch.Tensor) -> torch.Tensor:
        B, Cin, K, G_x, G_y = U.shape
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
      x: (B, C, G_x, G_y)
    """
    def __init__(self, C: int, G_x: int, G_y: int, Phi_f: torch.Tensor):
        super().__init__()
        assert Phi_f.ndim == 3, "Phi_f must be (K, G_x, G_y_r)"
        K, G_x_r, G_y_r = Phi_f.shape
        assert G_x_r == G_x, f"G_x mismatch: {G_x_r} vs {G_x}"

        self.C = int(C)
        self.G_x = int(G_x)
        self.G_y = int(G_y)
        self.K = int(K)
        self.G_y_r = int(G_y_r)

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
        x: (B, C, G_x, G_y)
        """
        B, C, G_x, G_y = x.shape
        assert C == self.C and G_x == self.G_x and G_y == self.G_y

        if x.dtype != torch.float32:
            x = x.to(torch.float32)

        # LayerNorm over channels, keep shape (B, C, G_x, G_y)
        z = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)  # (B, C, G_x, G_y)

        # 2D RFFT over spatial dimensions
        Xf = torch.fft.rfft2(z, dim=(-2, -1))  # (B, C, G_x, G_y_r) What is G_y_r, why not G_x_r also?

        # Project onto K modes with Phi_f:
        #   Xf (B, C, 1, G_x, G_y_r) * Phi_f^* (1, 1, K, G_x, G_y_r)
        Uf = Xf.unsqueeze(2) * self.Phi_f.conj().unsqueeze(0).unsqueeze(0)  # (B, C, K, G_x, G_y_r) what exactly does this do?

        # Back to spatial domain (circular) via inverse rfft2
        U = torch.fft.irfft2(Uf, s=(self.G_x, self.G_y), dim=(-2, -1))  # (B, C, K, G_x, G_y)

        # Per-mode channel mixing
        U_mix = self.W_modes(U)  # (B, C, K, G_x, G_y)

        # Aggregate over modes
        S = U_mix.sum(dim=2)  # (B, C, G_x, G_y)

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

    x: (B, C_in, G_x, G_y)
    Returns: (B, C_in * kernel_size^2, G_x, G_y)
    """
    assert x.dim() == 4
    assert kernel_size >= 1 and kernel_size % 2 == 1
    assert dilation >= 1

    if kernel_size == 1:
        return x

    B, C, G_x, G_y = x.shape
    radius = kernel_size // 2
    shifts: List[Tuple[int, int]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifts.append((dy * dilation, dx * dilation))

    patches = []
    for (dy, dx) in shifts:
        patches.append(torch.roll(x, shifts=(dy, dx), dims=(-2, -1)))
    return torch.cat(patches, dim=1)  # (B, C * kernel_size^2, G_x, G_y)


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
    Local lifting from (B, C_in, G_x, G_y) → (B, C_out, G_x, G_y).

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
    def __init__(self, kind: Optional[str] = "grid", grid_range=1.0):
        super().__init__()
        self.kind = None if kind is None else str(kind).lower()
        assert self.kind in {None, "grid"}
        self.grid_range = grid_range

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, G_x, G_y)
        if self.kind is None:
            return x
        B, C, G_x, G_y = x.shape
        device, dtype = x.device, x.dtype
        ys = torch.linspace(0, self.grid_range, G_x, device=device, dtype=dtype)
        xs = torch.linspace(0, self.grid_range, G_y, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # (G_x, G_y)
        yy = yy.expand(B, 1, G_x, G_y)
        xx = xx.expand(B, 1, G_x, G_y)
        return torch.cat([x, yy, xx], dim=1)


# =========================================================
# 4) Stacked spatial-only STU for 2D
# =========================================================


class StackedSTU2D_SpatialOnly(nn.Module):
    """
    Spatial-only STU stack for 2D inputs.

    I/O:
      forward(a): a (B, C_in, G_x, G_y) -> (B, C_out, G_x, G_y)
    """
    def __init__(
        self,
        G_x: int,
        G_y: int,
        grid_range: float,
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
        self.grid_range = float(grid_range)
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.C = int(C)
        self.depth_space = int(depth_space)
        self.k_space = int(k_space)

        # Positional embedding
        pe_kind = None if pos_embed_cfg is None else pos_embed_cfg.get("kind", "grid")
        self.pos_embed = PositionalEmbedding2D(kind=pe_kind, grid_range=self.grid_range)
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
            G_x=self.G_x,
            G_y=self.G_y,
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
            STULayerC2D(C=self.C, G_x=self.G_x, G_y=self.G_y, Phi_f=Phi_x)
            for _ in range(self.depth_space)
        ])

        # Projection to output channels
        self.head = nn.Conv2d(self.C, self.out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
          - x: (B, C_in, G_x, G_y)
        """
        assert x.dim() == 4, f"Expected 4D input, got {x.shape}"
        B, C, G_x, G_y = x.shape
        assert C == self.in_ch and G_x == self.G_x and G_y == self.G_y, \
            f"Expected (B,{self.in_ch},{self.G_x},{self.G_y}), got {x.shape}"

        h = self.pos_embed(x) # (B, C_in + pe_extra (2), G_x, G_y)
        h = self.lift(h)    # (B, C, G_x, G_y)
        for layer in self.layers:
            h = layer(h)
        y = self.head(h)
        return y  # (B, C_out, G_x, G_y)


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
        self.in_channels = int(in_channel)
        self.out_dim = int(out_dim)
        self.num_eigenfunc = int(num_eigenfunc)
        self.lifting_dim = int(lifting_dim)

        # G_x, G_y may not be known at construction time, so we lazily
        # initialize the core on the first forward call.
        self.G_x, self.G_y = grid_size
        
        k_space = max(1, self.num_eigenfunc * self.num_eigenfunc)
        
        basis_cache = os.path.join(
            os.path.dirname(__file__),
            "basis_cache"
        )
        
        self.core = StackedSTU2D_SpatialOnly(
            G_x=self.G_x,
            G_y=self.G_y,
            grid_range=grid_range,
            in_ch=self.in_channels,
            out_ch=self.out_dim,
            C=self.lifting_dim,
            depth_space=kernel_layers,
            k_space=k_space, 
            basis_cache=basis_cache,
            pos_embed_cfg={"kind": "grid"},
            lift_cfg={
                "kind": "linear",
                "kernel_size": 5,
                "dilation": 1,
                "hidden": [self.lifting_dim, self.lifting_dim],
                "act": "gelu",
                "dropout": 0.0,
                "norm": "group",
            },
        )

    def forward(self, x: torch.Tensor, grid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (B, G_x, G_y, C_in)

        Returns
        -------
        y: (B, G_x, G_y, C_out)
        """
        assert x.dim() == 4, f"Expected (B,G_x,G_y,C_in), got {x.shape}"
        B, G_x, G_y, Cin = x.shape
        assert Cin == self.in_channels, f"in_channels mismatch: {Cin} vs {self.in_channels}"
        
        x_ch_first = x.permute(0, 3, 1, 2).contiguous() # (B, C_in, G_x, G_y)
        y = self.core(x_ch_first)  # (B, C_out, G_x, G_y)
        return y.permute(0, 2, 3, 1).contiguous() # (B, G_x, G_y, C_out)

