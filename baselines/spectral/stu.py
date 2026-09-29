"""
This notebook mirrors the structure of your original STU script,
but replaces the backbone with a *temporal STU encoder* followed by a
*spatial STU operator*:

    X_{m-n+1:m} --[Temporal STU]--> H_{m+1} --[Spatial STU]--> X_{m+1}

Major Sections:
1) Imports & Setup
2) PDEBench download helpers (via DOI)
3) Data loaders & window builders
4) STU math blocks (basis + layers)
5) Model: Temporal STU encoder + Spatial STU operator
6) Training & benchmarking utilities
7) Example benchmark config & run (Burgers / DiffSorption)
"""

# =========================================================
# 0) Imports & Setup
# =========================================================
import os, math, time, json, fnmatch, random, warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import requests
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as tud
import matplotlib
import matplotlib.pyplot as plt
from tqdm.autonotebook import tqdm
from scipy.linalg import hilbert
import hashlib
try:
    from neuralop.models import FNO
except Exception as e:
    raise ImportError(
        "Could not import neuralop.models.FNO. Install with: "
        "pip install neuraloperator"
    ) from e
torch.set_default_dtype(torch.float32)
warnings.filterwarnings("ignore", category=UserWarning)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                      ("mps" if torch.backends.mps.is_available() else "cpu"))
print("Using device:", DEVICE)

matplotlib.use("Agg")  # headless backend for .py scripts


# =========================================================
# 1) PDEBench download helpers (via DOI)
# =========================================================
DATASET_DOI = "doi:10.18419/darus-2986"
DATAVERSE_API = "https://darus.uni-stuttgart.de/api"
BASE_DIR = "/u/noamkoren/SVDNO/baselines/spectral/"
SAVE_DIR = Path(BASE_DIR + "pdebench_data")
SAVE_DIR.mkdir(parents=True, exist_ok=True)


def md5sum(path, bufsize=1024 * 1024):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b: break
            h.update(b)
    return h.hexdigest()

def _extract_md5(data_file: dict):
    if "md5" in data_file and data_file["md5"]:
        return data_file["md5"]
    chk = data_file.get("checksum")
    if isinstance(chk, dict) and chk.get("type", "").lower() in {"md5", "md5sum"}:
        return chk.get("value")
    return None

def _list_dataverse_files(persistent_doi: str):
    url = (f"{DATAVERSE_API}/datasets/:persistentId/versions/:latest/files"
           f"?persistentId={persistent_doi}")
    r = requests.get(url, timeout=60); r.raise_for_status()
    payload = r.json()
    items = payload.get("data", payload)
    out = []
    for it in items:
        df = it.get("dataFile", {})
        fid = df.get("id")
        if not fid: continue
        label = it.get("label") or ""
        dlabel = it.get("directoryLabel") or ""
        path_label = f"{dlabel}/{label}" if dlabel else label
        md5 = _extract_md5(df)
        out.append({"id": fid, "label": label, "path_label": path_label, "md5": md5})
    return out

def resolve_files_by_prefix(name_or_glob: str):
    files = _list_dataverse_files(DATASET_DOI)
    use_glob = any(ch in name_or_glob for ch in "*?[")
    matches = []
    if use_glob:
        for f in files:
            if fnmatch.fnmatch(f["label"], name_or_glob):
                matches.append((f["id"], f["label"], f["md5"]))
    else:
        pref = name_or_glob.lower()
        for f in files:
            if f["label"].lower().startswith(pref):
                matches.append((f["id"], f["label"], f["md5"]))
    seen, uniq = set(), []
    for t in matches:
        if t[1] not in seen:
            uniq.append(t); seen.add(t[1])
    return uniq

def download(url, out_path, expected_md5=None, chunk=1024 * 1024 * 8):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        if expected_md5:
            actual = md5sum(out_path)
            if actual == expected_md5:
                print(f"[skip] Verified: {out_path.name}")
                return out_path
            else:
                print(f"[warn] MD5 mismatch, re-downloading: {out_path.name}")
        else:
            print(f"[skip] Exists: {out_path.name}")
            return out_path

    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        bar = tqdm(total=total, unit="B", unit_scale=True, desc=f"Downloading {out_path.name}")
        with open(out_path, "wb") as f:
            for chunk_bytes in r.iter_content(chunk_size=chunk):
                if chunk_bytes:
                    f.write(chunk_bytes); bar.update(len(chunk_bytes))
        bar.close()

    if expected_md5:
        actual = md5sum(out_path)
        if actual != expected_md5:
            raise RuntimeError(f"MD5 mismatch for {out_path}\n expected {expected_md5}\n got      {actual}")
    print(f"[ok] Saved: {out_path}")
    return out_path

def download_all_by_prefix(name_or_glob: str, out_dir: Path, limit: int | None = None):
    cand = resolve_files_by_prefix(name_or_glob)
    if not cand:
        raise RuntimeError(f"No files matched: {name_or_glob}")
    if limit is not None:
        cand = cand[:limit]
    print(f"Found {len(cand)} file(s) for '{name_or_glob}'.")
    out_paths = []
    for file_id, label, md5 in cand:
        url = f"https://darus.uni-stuttgart.de/api/access/datafile/{file_id}"
        out_path = out_dir / label
        print(f" -> {label} (id={file_id})")
        out_paths.append(download(url, out_path, expected_md5=md5))
    return out_paths

# Example downloads (uncomment what you need)
# download_all_by_prefix("1D_Advection_*", SAVE_DIR)
download_all_by_prefix("1D_Burgers_Sols_Nu0.001*", SAVE_DIR)
download_all_by_prefix("1D_diff-sorp*", SAVE_DIR)

# =========================================================
# 2) Print Results
# =========================================================

def print_table(df, name, max_rows=5):
    print(f"\n{name}:")
    if df is None or getattr(df, "empty", True):
        print("(empty)")
        return
    # Limit size for readability in terminals
    to_show = df.head(max_rows)
    # Safer string render for terminals
    with pd.option_context("display.max_columns", None,
                           "display.width", 120,
                           "display.max_colwidth", 60):
        print(to_show.to_string(index=False))

def plot_results_table_py(df_summary, title="Results", out_path="results_table.png"):
    """
    Save a simple table plot to PNG (no plt.show()).
    """
    if df_summary is None or getattr(df_summary, "empty", True):
        print("[plot] summary is empty; skipping figure.")
        return None

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")

    # Round numeric cells for compactness
    values = df_summary.copy()
    for col in values.columns:
        if np.issubdtype(values[col].dtype, np.number):
            values[col] = values[col].astype(float).round(4)

    tbl = ax.table(cellText=values.values.tolist(),
                   colLabels=values.columns.tolist(),
                   loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.2)
    ax.set_title(title)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot] saved: {out_path}")
    return out_path

def report_results(df_raw, df_summary, out_png="results_table.png"):
    print_table(df_raw, "Raw rows (first 5)")
    print_table(df_summary, "Summary (full)")
    plot_results_table_py(df_summary,
                          title="STU (Temporal→Spatial) — Validation MSE & Train Time",
                          out_path=out_png)

def plot_loss_vs_horizon(df_summary, model_name, save_dir="plots", title_suffix=""):
    if df_summary is None or df_summary.empty:
        print("[plot_loss_vs_horizon] Empty dataframe, skipping.")
        return

    os.makedirs(save_dir, exist_ok=True)
    systems = df_summary["system"].unique()
    for sys_name in systems:
        sub = df_summary[df_summary["system"] == sys_name].copy()
        if sub.empty:
            continue

        fig, ax = plt.subplots(figsize=(7, 5))
        for model in sorted(sub["model"].unique()):
            ss = sub[sub["model"] == model].sort_values("horizon_steps")
            x = ss["horizon_steps"].to_numpy()
            y = ss["mean_mse"].to_numpy()

            # ✅ SIMPLE CURVE, NO ERROR BARS
            ax.plot(x, y, "-o", markersize=3, label=model)


        ax.set_title(f"{sys_name} — Validation MSE vs Horizon{title_suffix}")
        ax.set_xlabel("Prediction horizon (steps)")
        ax.set_ylabel("Validation MSE")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out_path = os.path.join(save_dir, f"{sys_name}_{model_name}_loss_vs_horizon.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[plot] Saved: {out_path}")

def plot_y_vs_yhat(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    epoch: int,
    out_dir: str | None = None,
    prefix: str = "val",
    model_name: str = "model",
):
    """
    Plot original data y_true and predicted y_pred for each output channel.
    y_true, y_pred: (C_out, X_len)
    Saves PNGs if out_dir is given; otherwise uses plt.show().
    """
    y_true = y_true.detach().cpu().numpy()
    y_pred = y_pred.detach().cpu().numpy()
    C_out, X_len = y_true.shape

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)

    xs = np.arange(X_len)
    for c in range(C_out):
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(xs, y_true[c], label="y (true)")
        ax.plot(xs, y_pred[c], linestyle="--", label="y_hat (pred)")
        ax.set_xlabel("space index (x)")
        ax.set_ylabel(f"channel {c}")
        ax.set_title(f"{model_name} {prefix} window — epoch {epoch}, channel {c}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        if out_dir is not None:
            fname = f"{prefix}_epoch{epoch:04d}_ch{c}.png"
            fig.savefig(os.path.join(out_dir, fname), dpi=150)
            plt.close(fig)
        else:
            plt.show()


# =========================================================
# 3) Data loaders & window builders
# =========================================================

def load_pdebench_1d(path: str):
    """
    Load 1D PDEBench-like files.
    N - number of samples
    C_in / V - number of input channels / variables
    S_total - total number of time steps
    X_len - spatial length (1D)
    Returns:
      traj: (N, C_in, S_total, X_len) float32
      info: dict with N, C_in, S_total, X_len
    """
    with h5py.File(path, "r") as f:
        if "data" in f or "tensor" in f:
            dkey = "data" if "data" in f else "tensor"
            arr = f[dkey][...]  # (N,S,X) or (N,S,X,V)
            if arr.ndim == 3:
                arr = arr[..., None]  # -> (N,S,X,1)
            N, S, X, V = arr.shape
            t = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().float()  # (N, V, S, X)
            info = {"N": N, "C_in": V, "S_total": S, "X_len": X}
            return t, info

        # fall back: grouped layout
        keys = sorted(f.keys())
        if not keys:
            raise KeyError(f"{path}: empty file")
        tensors = []
        for k in keys:
            g = f[k]
            if "data" in g:
                arr = g["data"][...]
            elif "tensor" in g:
                arr = g["tensor"][...]
            else:
                raise KeyError(f"{path}: group '{k}' missing 'data'/'tensor'")
            if arr.ndim == 2:  # (S,X) -> (S,X,1)
                arr = arr[..., None]
            S, X, V = arr.shape
            t = torch.from_numpy(arr).permute(2, 0, 1).contiguous().float()  # (V,S,X)
            tensors.append(t)
        traj = torch.stack(tensors, dim=0)  # (N, V, S, X)
        N, V, S, X = traj.shape
        info = {"N": N, "C_in": V, "S_total": S, "X_len": X}
        return traj, info

def make_temporal_windows(
    traj: torch.Tensor,
    n_hist: int,
    step_ahead: int,
    channels_to_predict: List[int],
):
    """
    From full trajectories (N, C_in, S_total, X_len),
    build (X_hist, Y_next) samples:

      X_hist[i] = frames t..t+n_hist-1
      Y_next[i] = frame  t+n_hist-1 + step_ahead   (for the selected channels)

    Returns:
      X_hist: (M, n_hist, C_in, X_len)
      Y_next: (M, C_out,  X_len)
    """
    N, C_in, S_total, X_len = traj.shape
    C_out = len(channels_to_predict)
    max_t = S_total - n_hist - step_ahead + 1
    if max_t <= 0:
        raise ValueError(f"Insufficient time frames for n_hist={n_hist} step_ahead={step_ahead} S_total={S_total}")

    xs, ys = [], []
    for n_idx in range(N):
        for t0 in range(max_t):
            t1 = t0 + n_hist
            tY = t1 - 1 + step_ahead
            xwin = traj[n_idx, :, t0:t1, :]                  # (C_in, n_hist, X)
            ywin = traj[n_idx, channels_to_predict, tY, :]   # (C_out, X)
            xs.append(torch.permute(xwin, (1, 0, 2)))        # -> (n_hist, C_in, X)
            ys.append(ywin)
    X_hist = torch.stack(xs, dim=0).contiguous()
    Y_next = torch.stack(ys, dim=0).contiguous()
    
    X_hist = X_hist.float().contiguous() # X_hist: (M, n_hist, C_in, X_len)
    Y_next = Y_next.float().contiguous() # Y_next: (M, C_out, X_len)

    return X_hist, Y_next

class XYWindowsDataset(tud.Dataset):
    def __init__(self, X, Y):
        self.X, self.Y = X, Y
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i): return self.X[i], self.Y[i]

def split_train_val(X, Y, n_train: int, n_val: int, seed: int = 123): 
    assert n_train + n_val <= X.shape[0] 
    rng = np.random.default_rng(seed) 
    idx = np.arange(X.shape[0]); rng.shuffle(idx) 
    tr_idx = idx[:n_train]; va_idx = idx[n_train:n_train+n_val] 
    return (X[tr_idx], Y[tr_idx]), (X[va_idx], Y[va_idx])


def split_trajectories(traj: torch.Tensor, val_ratio=0.2, seed=123):
    N = traj.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(N)
    n_val = max(1, int(round(N * val_ratio)))
    val_ids = idx[:n_val]
    train_ids = idx[n_val:]
    return train_ids, val_ids


def split_trajectories_counts(
    traj: torch.Tensor,
    n_train: int | None = None,
    n_val:   int | None = None,
    n_test:  int | None = None,
    *,
    seed: int = 123,
    shuffle: bool = True,
    fill_to: str = "train",   # if 2+ counts are None, put all leftover into this split
):
    """
    Split by *trajectory index* into train/val/test using exact counts.

    Rules:
      - If all three provided (none is None): their sum must equal N.
      - If exactly one is None: it will be set to (N - sum(other two)).
      - If two or three are None: all leftover goes to `fill_to` and the others become 0.
    """
    N = traj.shape[0]
    if N <= 0:
        raise ValueError("traj must have at least one trajectory (N>=1).")

    if fill_to not in {"train", "val", "test"}:
        raise ValueError("fill_to must be one of {'train','val','test'}")

    given = {"train": n_train, "val": n_val, "test": n_test}
    for k, v in given.items():
        if v is not None and v < 0:
            raise ValueError(f"{k} count cannot be negative (got {v}).")

    num_none = sum(v is None for v in given.values())
    known_sum = sum(v for v in given.values() if v is not None)

    if num_none == 0:
        if known_sum != N:
            raise ValueError(f"n_train+n_val+n_test must equal N={N} (got {known_sum}).")
    elif num_none == 1:
        missing_key = next(k for k, v in given.items() if v is None)
        rem = N - known_sum
        if rem < 0:
            raise ValueError(f"Counts exceed N={N} (excess={-rem}).")
        given[missing_key] = rem
    else:
        # Two or three missing: dump all remaining into `fill_to`
        rem = N - known_sum
        if rem < 0:
            raise ValueError(f"Counts exceed N={N} (excess={-rem}).")
        for k in list(given.keys()):
            if given[k] is None:
                given[k] = 0
        given[fill_to] += rem

    # Final sanity
    if sum(given.values()) != N:
        raise RuntimeError("Internal error: split does not sum to N.")

    # Build indices
    rng = np.random.default_rng(seed)
    idx = np.arange(N)
    if shuffle:
        rng.shuffle(idx)

    n_tr, n_va, n_te = given["train"], given["val"], given["test"]
    i0 = 0
    train_ids = idx[i0:i0+n_tr]; i0 += n_tr
    val_ids   = idx[i0:i0+n_va]; i0 += n_va
    test_ids  = idx[i0:i0+n_te]

    # Return as numpy arrays (or torch tensors—your call)
    return train_ids, val_ids, test_ids


# =========================================================
# FNO
# =========================================================

class FNO_WindowsAdapter(nn.Module):
    """
    Adapter so FNO can be trained in the same pipeline:
      Input:  X_hist (B, n_hist, C_in, T)
      Uses:   last frame only (Markov-1)
      Output: (B, C_out, T)
    """
    def __init__(
        self,
        T: int,
        c_in: int,
        c_out: int,
        hidden: int = 64,
        depth: int = 4,
        modes: int = 16,
        use_ext_pos_embed: bool = False,   # if True, append grid channel ourselves
        lift_kind: str | None = None,      # if given, use our lift before FNO
        lift_kernel: int = 1,
    ):
        super().__init__()
        self.use_ext_pos = bool(use_ext_pos_embed)

        # Optional simple lifting (our own) before FNO, disables FNO's internal lift
        self.external_lift = None
        fno_in_ch = c_in + (1 if self.use_ext_pos else 0)
        if lift_kind in {"linear", "mlp"}:
            # simple local lift using conv1d; match your LocalLift1D behavior
            ks = max(1, int(lift_kernel))
            pad = (ks - 1) // 2
            self.external_lift = nn.Conv1d(fno_in_ch, hidden, kernel_size=ks,
                                           padding=pad, padding_mode="circular", bias=True)
            fno_in_ch = hidden

        # Build FNO (disable its positional embedding if we add our own grid)
        self.fno = FNO(
            n_modes=(modes,),
            in_channels=fno_in_ch,
            out_channels=c_out,
            hidden_channels=hidden,
            n_layers=depth,
            positional_embedding=None if self.use_ext_pos or self.external_lift is not None else "grid"
        )

        # If the FNO object exposes an internal lifting module, neutralize it when we lift ourselves
        if self.external_lift is not None:
            for attr in ("lifting", "lift"):
                if hasattr(self.fno, attr) and isinstance(getattr(self.fno, attr), nn.Module):
                    setattr(self.fno, attr, nn.Identity())

    def _append_grid(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        B, _, T = x.shape
        coords = torch.linspace(-1.0, 1.0, T, device=x.device, dtype=x.dtype).expand(B, 1, T)
        return torch.cat([x, coords], dim=1)

    def forward(self, X_hist: torch.Tensor) -> torch.Tensor:
        # X_hist: (B, n_hist, C_in, T) → take last frame
        x = X_hist[:, -1]  # (B, C_in, T)

        if self.use_ext_pos:
            x = self._append_grid(x)

        if self.external_lift is not None:
            x = self.external_lift(x)

        y = self.fno(x)  # (B, C_out, T)
        return y

def build_fno_adapter(
    T: int, C_in: int, C_out: int, fno_cfg: dict
) -> nn.Module:
    return FNO_WindowsAdapter(
        T=T,
        c_in=C_in,
        c_out=C_out,
        hidden=int(fno_cfg.get("C", 64)),
        depth=int(fno_cfg.get("depth", 4)),
        modes=int(fno_cfg.get("modes", 16)),
        use_ext_pos_embed=bool(fno_cfg.get("pos_embed_grid", False)),
        lift_kind=fno_cfg.get("lift_kind", None),          # None | "linear" | "mlp" (we use conv for both)
        lift_kernel=int(fno_cfg.get("lift_kernel", 1)),
    )


# =========================================================
# 4) STU math blocks (basis + layers)
# =========================================================

@torch.no_grad()
def build_stu_basis_rfft(
    filter_len: int,
    k: int,
    basis: str = "hilbert",
    cache_dir: str | Path = "./basis_cache",
):
    """
    Return top-K eigenvectors (Hilbert basis) in frequency domain (RFFT).
    Output: Phi_f (K, T_r), complex
    """
    L = int(filter_len); assert 1 <= k <= L
    basis = basis.lower(); assert basis == "hilbert"
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{basis}_rfft_L{L}.pt"

    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        w = payload["eigvals"]; V_f = payload["eigvecs_rfft"]
        assert isinstance(w, torch.Tensor) and w.ndim == 1 and w.numel() == L
        T_r = L // 2 + 1
        assert isinstance(V_f, torch.Tensor) and V_f.shape == (L, T_r)
    else:
        Z = torch.tensor(hilbert(L), dtype=torch.float64)
        w, V = torch.linalg.eigh(Z)                   # ascending λ
        V_t = V.T                                     # (L, L)
        V_f = torch.fft.rfft(V_t, n=L, dim=-1)       # (L, T_r)
        torch.save({"eigvals": w.cpu(), "eigvecs_rfft": V_f.to(torch.complex64).cpu()}, cache_path)

    idx = torch.argsort(w, descending=True)[:k]
    Phi_f = V_f[idx]  # (K, T_r)
    return Phi_f

@torch.no_grad()
def build_stu_basis_time(filter_len: int, k: int, dtype=torch.float32):
    """
    Return top-K Hilbert eigenvectors in the TIME domain.
    Phi_t: (K, n_hist) real-valued, no FFT used here.
    """
    from scipy.linalg import hilbert
    L = int(filter_len)
    assert 1 <= k <= L
    # Hilbert matrix and eigen-decomp
    Z = torch.tensor(hilbert(L), dtype=torch.float64)
    w, V = torch.linalg.eigh(Z)            # ascending eigenvalues
    Vt = V.T.to(dtype)                     # (L, L) -> time-domain eigenvectors as rows
    idx = torch.argsort(w, descending=True)[:k]
    Phi_t = Vt[idx]                        # (K, L)
    # L2-normalize each basis vector (optional but recommended)
    Phi_t = Phi_t / (Phi_t.norm(dim=1, keepdim=True) + 1e-12)
    return Phi_t.contiguous()              # (K, n_hist)

class ChannelMatrixBank(nn.Module):
    """Per-mode channel mixer: for each mode k, W_k ∈ R^{C×C}."""
    def __init__(self, C: int, K: int):
        super().__init__()
        self.C, self.K = int(C), int(K)
        self.weight = nn.Parameter(torch.empty(self.K, self.C, self.C))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, U: torch.Tensor) -> torch.Tensor:
        # U: (B, C, K, T) -> Y: (B, C, K, T)
        B, Cin, K, T = U.shape
        assert Cin == self.C and K == self.K
        # ensure dtype match with weights
        if U.dtype != self.weight.dtype:
            U = U.to(self.weight.dtype)
        # b c k t , k o c -> b o k t
        return torch.einsum('bckt,koc->bokt', U, self.weight)

class STULayerC(nn.Module):
    """
    STU layer (ring): FFT-based circular correlation with fixed basis,
    per-mode channel mixing, GLU, residual.
    Input/Output: (B, C, T)
    """
    def __init__(self, C: int, T: int, Phi_f: torch.Tensor):
        super().__init__()
        assert Phi_f.ndim == 2
        K, T_r = Phi_f.shape
        self.C, self.T, self.K, self.T_r = int(C), int(T), int(K), int(T_r)
        self.register_buffer("Phi_f", Phi_f.clone())  # (K, T_r) complex

        self.W = ChannelMatrixBank(C=self.C, K=self.K)
        self.glu_val  = nn.Conv1d(self.C, self.C, 1)
        self.glu_gate = nn.Conv1d(self.C, self.C, 1)
        self.norm = nn.LayerNorm(self.C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        assert C == self.C and T == self.T
        # make sure everything is float32 unless you deliberately use float64
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        z = self.norm(x.transpose(1, 2)).transpose(1, 2)      # (B,C,T)
        
        # TODO: what about posisional encoding?

        Xf = torch.fft.rfft(z, dim=-1)                        # (B,C,T_r)
        Uf = Xf.unsqueeze(2) * self.Phi_f.conj().unsqueeze(0).unsqueeze(0)  # (B,C,K,T_r)
        U  = torch.fft.irfft(Uf, n=self.T, dim=-1)            # (B,C,K,T)

        U_mixed = self.W(U)                                   # (B,C,K,T)
        S = U_mixed.sum(dim=2)                                # (B,C,T)

        V = self.glu_val(S)
        G = torch.sigmoid(self.glu_gate(S))
        out = V * G
        return x + out

# =========================================================
# 5) Model: Temporal STU encoder + Spatial STU operator
# =========================================================

def local_patchify_1d(x: torch.Tensor, kernel_size: int = 1, dilation: int = 1) -> torch.Tensor:
    """
    Build per-position local neighborhood vectors for a 1-D signal using periodic (circular) shifts.
    This avoids unfold/im2col buffers and works well for 1-D periodic PDEs.

    Args:
        x:           (B, C_in, T) input field
        kernel_size: odd >= 1, the number of neighbors in the receptive field
        dilation:    >= 1, spacing between neighbors

    Returns:
        patches: (B, C_in * kernel_size, T), stacking neighbors in channel dim
                 order of channels corresponds to shifts: [-half..0..+half] * dilation
    """
    assert x.dim() == 3, "expected (B, C_in, T)"
    assert kernel_size >= 1 and kernel_size % 2 == 1, "kernel_size must be odd"
    assert dilation >= 1, "dilation must be >= 1"

    if kernel_size == 1:
        # fast path: no neighborhood → identical to input
        return x

    B, Cin, T = x.shape
    half = kernel_size // 2
    patches = []
    # offsets: e.g., k=5,d=2 → [-4, -2, 0, +2, +4]
    for i in range(-half, half + 1):
        shift = i * dilation
        patches.append(torch.roll(x, shifts=shift, dims=-1))
    return torch.cat(patches, dim=1)  # (B, Cin * k, T)


def _make_activation(name: Optional[str]) -> nn.Module:
    """
    Return a lightweight activation module. Defaults to GELU if name is None/"gelu".
    """
    if name is None or name.lower() == "gelu":
        return nn.GELU()
    name = name.lower()
    if name == "relu": return nn.ReLU(inplace=True)
    if name == "silu": return nn.SiLU(inplace=True)
    if name == "tanh": return nn.Tanh()
    if name == "identity": return nn.Identity()
    raise ValueError(f"unknown activation: {name}")


class LocalLift1D(nn.Module):
    """
    A local, per-position *lifting* that mixes channels and neighbors.

    kind:
      • "linear": Conv1d with circular padding (kernel_size=k, dilation=d)
      • "mlp":    local patch (C_in*k) → 1×1 MLP → C_out
    I/O: (B, C_in, T) → (B, C_out, T)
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
        norm: Optional[str] = None,   # "layer" | "group" | None
    ):
        super().__init__()
        assert c_in > 0 and c_out > 0
        assert kernel_size >= 1 and kernel_size % 2 == 1
        assert dilation >= 1
        kind = kind.lower(); assert kind in {"linear", "mlp"}

        self.kind, self.c_in, self.c_out = kind, c_in, c_out
        self.kernel_size, self.dilation = kernel_size, dilation

        if kind == "linear":
            padding = dilation * (kernel_size - 1) // 2
            self.net = nn.Conv1d(
                in_channels=c_in, out_channels=c_out,
                kernel_size=kernel_size, dilation=dilation,
                padding=padding, padding_mode="circular", bias=True,
            )
        else:
            mlp_in = c_in * kernel_size
            if hidden is None or len(hidden) == 0:
                hidden = [max(c_out, mlp_in)]
            layers: List[nn.Module] = []
            dims = [mlp_in] + list(hidden) + [c_out]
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
            num_groups = 8
            while c_out % num_groups != 0 and num_groups > 1:
                num_groups //= 2
            self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=c_out, affine=True)
        else:
            raise ValueError(f"unknown norm: {norm}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "linear":
            y = self.net(x)
        else:
            patches = local_patchify_1d(x, self.kernel_size, self.dilation)  # (B, C_in*k, T)
            y = self.net(patches)
        return self.norm(y)


class PositionalEmbedding1D(nn.Module):
    """
    Pluggable positional embedding for 1D grids.
    kind="grid": append a single coordinate channel normalized to [-1, 1].
    kind=None: identity (no change).
    """
    def __init__(self, kind: Optional[str] = "grid"):
        super().__init__()
        self.kind = None if kind is None else str(kind).lower()
        assert self.kind in {None, "grid"}, f"unknown positional embedding: {kind}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, T)
        if self.kind is None:
            return x
        B, C, T = x.shape
        device, dtype = x.device, x.dtype
        if self.kind == "grid":
            # coordinates in [-1, 1]
            coords = torch.linspace(-1.0, 1.0, T, device=device, dtype=dtype)
            coords = coords.expand(B, 1, T)  # (B,1,T)
            return torch.cat([x, coords], dim=1)  # (B, C+1, T)
        raise RuntimeError("unreachable")

# Refael
class StackedSTU1D_SpatialOnly(nn.Module):
    """
    Old 'StackedSTU1D' behavior:
      one-shot spatial STU on a single frame with:
        • optional positional embedding (spatial grid channel)
        • configurable local lift (LocalLift1D: 'linear' or 'mlp')
    I/O:
      forward(X_hist): X_hist (B, n_hist, C_in, T) -> (B, C_out, T)   (uses last frame only)
      forward(x_t):    x_t      (B,        C_in, T) -> (B, C_out, T)
    """
    def __init__(
        self,
        T: int,
        in_ch: int,
        out_ch: int,
        *,
        C: int = 64,
        depth_space: int = 4,
        k_space: int = 8,
        basis_cache: str = "./basis_cache",
        pos_embed_cfg: dict | None = None,     # e.g. {"kind": "grid"} or None
        lift_cfg: dict | None = None,          # e.g. {"kind":"mlp","kernel_size":5,"hidden":[64,64]}
    ):
        super().__init__()
        self.T = int(T)
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.C = int(C)
        self.depth_space = int(depth_space)
        self.k_space = int(k_space)

        # --- Positional embedding (spatial) ---
        pe_kind = None if pos_embed_cfg is None else pos_embed_cfg.get("kind", "grid")
        self.pos_embed = PositionalEmbedding1D(kind=pe_kind)
        pe_extra = 0 if pe_kind in (None, "none") else 1  # +1 coord channel if using "grid"

        # --- Lifting (local, kernelized) ---
        lift_cfg = lift_cfg or {}
        self.lift = LocalLift1D(
            c_in=self.in_ch + pe_extra,
            c_out=self.C,
            kind=lift_cfg.get("kind", "linear"),           # "linear" | "mlp"
            kernel_size=lift_cfg.get("kernel_size", 1),    # odd
            dilation=lift_cfg.get("dilation", 1),
            hidden=lift_cfg.get("hidden"),
            act=lift_cfg.get("act", "gelu"),
            dropout=lift_cfg.get("dropout", 0.0),
            norm=lift_cfg.get("norm", None),               # "layer" | "group" | None
        )

        # --- Spatial STU basis & layers over length T ---
        Phi_x = build_stu_basis_rfft(filter_len=T, k=k_space, basis="hilbert", cache_dir=basis_cache)
        self.layers = nn.ModuleList([STULayerC(C=self.C, T=T, Phi_f=Phi_x) for _ in range(self.depth_space)])

        # --- Head ---
        self.head = nn.Conv1d(self.C, self.out_ch, kernel_size=1)

    def forward(self, x):
        """
        Accept either:
          • X_hist: (B, n_hist, C_in, T)  -> uses last frame
          • x_t:    (B,        C_in, T)
        """
        if x.dim() == 4:
            # X_hist: (B, n_hist, C_in, T) -> last frame
            x = x[:, -1]  # (B, C_in, T)
        assert x.dim() == 3 and x.size(1) == self.in_ch and x.size(2) == self.T, \
            f"expected (B,{self.in_ch},{self.T}), got {tuple(x.shape)}"

        h = self.pos_embed(x)     # (B, in_ch[+1], T)
        h = self.lift(h)          # (B, C, T)
        for layer in self.layers:
            h = layer(h)          # (B, C, T)
        y = self.head(h)          # (B, out_ch, T)
        return y

def build_stacked_spatial_only(
    T: int, C_in: int, C_out: int, cfg: dict
) -> nn.Module:
    return StackedSTU1D_SpatialOnly(
        T=T,
        in_ch=C_in,
        out_ch=C_out,
        C=int(cfg.get("C", 64)),
        depth_space=int(cfg.get("depth_space", 4)),
        k_space=int(cfg.get("k_space", 8)),
        basis_cache=cfg.get("basis_cache", "./basis_cache"),
        pos_embed_cfg=cfg.get("pos_embed_cfg", None),   # e.g. {"kind":"grid"}
        lift_cfg=cfg.get("lift_cfg", None),             # e.g. {"kind":"mlp","kernel_size":5,"hidden":[64,64]}
    )

class TemporalSTUEncoder1D(nn.Module):
    """
    X_hist: (B, n_hist, C_in, T) --> H_{m+1}: (B, C, T)
    STU is applied ALONG TIME (length = n_hist) at each spatial position.
    """
    def __init__(
        self,
        n_hist: int,
        c_in: int,
        c_model: int,
        depth: int = 2,
        k_time: int = 8,
        basis_cache: str = "./basis_cache",
        readout: str = "last",  # 'last' or 'conv'
    ):
        super().__init__()
        self.n = int(n_hist)
        self.c = int(c_model)
        self.readout_kind = readout

        # per-frame tokenizer across channels (1x1 conv)
        self.tokenizer = nn.Sequential(
            nn.Conv1d(c_in, c_model, 1),
            nn.GELU(),
            nn.Conv1d(c_model, c_model, 1),
        )

        Phi_t = build_stu_basis_rfft(filter_len=n_hist, k=k_time, basis="hilbert", cache_dir=basis_cache)
        self.layers = nn.ModuleList([STULayerC(C=c_model, T=n_hist, Phi_f=Phi_t) for _ in range(depth)])
        self.readout_conv = (nn.Conv1d(c_model, c_model, 1) if readout == "conv" else None)

    def forward(self, X_hist: torch.Tensor) -> torch.Tensor:
        B, n, C_in, T = X_hist.shape
        assert n == self.n
        x = X_hist.reshape(B*n, C_in, T)       # (B*n, C_in, T)
        tok = self.tokenizer(x)                # (B*n, C, T)

        # (B, n, C, T) -> (B*T, C, n)
        tok = tok.view(B, n, self.c, T).permute(0, 3, 2, 1).contiguous()  # (B, T, C, n)
        seq = tok.view(B*T, self.c, n)                                     # (B*T, C, n)

        h = seq
        for layer in self.layers:
            h = layer(h)                          # (B*T, C, n)

        if self.readout_conv is not None:
            h = self.readout_conv(h)
        h_last = h[..., -1]                       # (B*T, C)

        H = h_last.view(B, T, self.c).permute(0, 2, 1).contiguous()  # (B, C, T)
        return H

class TemporalProjection(nn.Module):
    """
    Pure time-domain projection encoder:
      - No FFT
      - No 1x1 convs
      - Optionally a small nn.Linear across channels (toggleable)
    X_hist: (B, n_hist, C_in, T)  ->  H: (B, C_model, T)
    """
    def __init__(
        self,
        n_hist: int,
        c_in: int,
        c_model: int,
        k_time: int = 8,
        use_channel_linear: bool = False,  # if False, require c_model == c_in
        aggregate: str = "sum",            # "sum" or "linear"
    ):
        super().__init__()
        self.n = int(n_hist)
        self.c_in = int(c_in)
        self.c = int(c_model)
        self.aggregate = aggregate

        if not use_channel_linear:
            if self.c != self.c_in:
                raise ValueError("c_model must equal c_in when use_channel_linear=False.")
            self.channel_proj = None
        else:
            # Linear across channels (not a convolution)
            self.channel_proj = nn.Linear(self.c_in, self.c, bias=True)

        # Time-domain basis Φ_t: (K, n_hist)
        self.register_buffer("Phi_t", build_stu_basis_time(self.n, k_time))  # real (K, n_hist)

        if aggregate == "linear":
            # tiny linear over K coefficients -> 1 scalar per channel
            self.reduceK = nn.Linear(k_time, 1, bias=True)
        elif aggregate == "sum":
            self.reduceK = None
        else:
            raise ValueError("aggregate must be 'sum' or 'linear'")

    def forward(self, X_hist: torch.Tensor) -> torch.Tensor:
        """
        X_hist: (B, n_hist, C_in, T)
        Returns H: (B, C_model, T)
        """
        B, n, C_in, T = X_hist.shape
        assert n == self.n and C_in == self.c_in

        # Optionally map channels (per time & position) using nn.Linear (not conv)
        if self.channel_proj is not None:
            # reshape -> (B*n*T, C_in) -> linear -> (B*n*T, C_model) -> back
            x = X_hist.permute(0, 1, 3, 2).reshape(B*n*T, C_in)          # (B*n*T, C_in)
            x = self.channel_proj(x)                                     # (B*n*T, C_model)
            Xc = x.view(B, n, T, self.c).permute(0, 1, 3, 2).contiguous()# (B, n, C, T)
        else:
            # keep channels
            Xc = X_hist  # (B, n, C, T) with C == C_model

        # Reorder to sequences per spatial position: (B, T, C, n)
        seq = Xc.permute(0, 3, 2, 1).contiguous()    # (B, T, C, n_hist)

        # Flatten spatial positions: (B*T, C, n_hist)
        seq = seq.view(B*T, self.c, self.n)

        # --- Pure projection onto K basis vectors (no FFT): m = <u, Phi> ---
        # seq: (B*T, C, n), Phi: (K, n) -> m: (B*T, C, K)
        m = torch.einsum('bcn,kn->bck', seq, self.Phi_t)

        # Aggregate K -> 1 per (B*T, C, ·)
        if self.reduceK is None:         # sum
            h = m.sum(dim=-1)            # (B*T, C)
        else:                             # tiny linear over K
            h = self.reduceK(m).squeeze(-1)  # (B*T, C)

        # Back to (B, C, T)
        H = h.view(B, T, self.c).permute(0, 2, 1).contiguous()  # (B, C, T)
        return H

class STU_Temporal_then_Spatial1D(nn.Module):
    """
    X_{m-n+1:m} --[temporal encoder]--> H_{m+1} --[spatial STU]--> X_{m+1}

    temporal_encoder: 
        "stu"        -> TemporalSTUEncoder1D (full spectral)
        "projection" -> TemporalProjectionNoFFT (no FFT, no conv)
    """
    def __init__(
        self,
        T: int,
        n_hist: int,
        c_in: int,
        c_out: int,
        c_model: int = 64,
        depth_time: int = 2,
        depth_space: int = 4,
        k_time: int = 8,
        k_space: int = 8,
        basis_cache: str = "./basis_cache",
        temporal_encoder: str = "spectral",
        use_channel_linear: bool = False,
        aggregate: str = "sum",
    ):
        super().__init__()
        self.temporal_encoder_type = temporal_encoder.lower()
        self.c_model = c_model

        # --- Temporal encoder ---
        if self.temporal_encoder_type == "kernel":
            self.encoder_t = TemporalSTUEncoder1D(
                n_hist=n_hist, c_in=c_in, c_model=c_model,
                depth=depth_time, k_time=k_time,
                basis_cache=basis_cache, readout="last"
            )
        elif self.temporal_encoder_type == "spectral":
            self.encoder_t = TemporalProjection(
                n_hist=n_hist, c_in=c_in, c_model=c_model,
                k_time=k_time,
                use_channel_linear=use_channel_linear,
                aggregate=aggregate,
            )
        else:
            raise ValueError("temporal_encoder must be 'spectral' or 'kernel'")

        # --- Spatial STU (same for both) ---
        Phi_x = build_stu_basis_rfft(filter_len=T, k=k_space, basis="hilbert", cache_dir=basis_cache)
        self.spatial_layers = nn.ModuleList([
            STULayerC(C=c_model, T=T, Phi_f=Phi_x) for _ in range(depth_space)
        ])
        self.head = nn.Conv1d(c_model, c_out, kernel_size=1)

    def forward(self, X_hist: torch.Tensor) -> torch.Tensor:
        H = self.encoder_t(X_hist)                 # (B, C, T)
        y = H
        for layer in self.spatial_layers:
            y = layer(y)                           # (B, C, T)
        return self.head(y)                        # (B, C_out, T)

    def extra_repr(self) -> str:
        # Show encoder type when printing the model
        return f"temporal_encoder='{self.temporal_encoder_type}', c_model={self.c_model}"

# =========================================================
# 6) Training & benchmarking utilities
# =========================================================

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def param_count(module: nn.Module) -> int:
    total = 0
    for p in module.parameters():
        if not p.requires_grad: continue
        total += (2 if p.is_complex() else 1) * p.numel()
    return total

def model_uses_complex(model: nn.Module) -> bool:
    if any(p.is_complex() for p in model.parameters()): return True
    if any(b.is_complex() for b in model.buffers()): return True
    return False

def train_model(
    model: nn.Module,
    Xtr: torch.Tensor,
    Ytr: torch.Tensor,
    Xva: torch.Tensor,
    Yva: torch.Tensor,
    epochs=100,
    plot_every=1,
    batch_size=64,
    lr=1e-3,
    amp: bool = True,
    verbose: bool = True,
    device: torch.device = DEVICE,
    model_name: str = "model",
    rollout_traj_val=None,
    rollout_channels=None,
    rollout_info=None,
):
    model = model.to(device)

    # keep dataset on CPU; use pin_memory for CUDA
    pin_ok = (device.type == "cuda")
    train_loader = tud.DataLoader(
        XYWindowsDataset(Xtr, Ytr),
        batch_size=batch_size, shuffle=True,
        pin_memory=pin_ok, num_workers=0, drop_last=False
    )

    val_loader = tud.DataLoader(
        XYWindowsDataset(Xva, Yva),
        batch_size=batch_size, shuffle=False,
        pin_memory=pin_ok, num_workers=0, drop_last=False
    )
   
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    amp_enabled = (amp and device.type == "cuda" and not model_uses_complex(model))
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)

    train_losses, val_losses = [], []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)  # (B, n_hist, C_in, T)
            yb = yb.to(device, non_blocking=True)  # (B, C_out, T)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=amp_enabled):
                yhat = model(xb)
                loss = loss_fn(yhat, yb)
            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward(); opt.step()
            total += loss.item() * xb.size(0)

        epoch_loss = total / Xtr.size(0)
            
        model.eval()
        val_total, val_count = 0.0, 0
        with torch.inference_mode(), torch.amp.autocast('cuda', enabled=amp_enabled):
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                yh = model(xb)
                val_total += loss_fn(yh, yb).item() * xb.size(0)
                val_count += xb.size(0)
        val_loss = val_total / max(1, val_count)


        train_losses.append(epoch_loss); val_losses.append(val_loss)
        if verbose and (epoch % max(1, epochs // 10) == 0):
            print(f"epoch {epoch:4d} | train {epoch_loss:.4e} | val {val_loss:.4e}")        
        if (plot_every is not None) and (epoch % plot_every == 0):
           
            with torch.inference_mode(), torch.amp.autocast('cuda', enabled=amp_enabled):
                # just take the first validation sample
                xb_plot = Xva[0:1].to(device, non_blocking=True)   # (1, n_hist, C_in, T)
                yb_plot = Yva[0:1].to(device, non_blocking=True)   # (1, C_out, T)
                yhat_plot = model(xb_plot)                         # (1, C_out, T)

            # remove batch dim: (C_out, T)
            y_true_1 = yb_plot[0]
            y_pred_1 = yhat_plot[0]

            # you can point this to BASE_DIR + "plots/epoch_inspection" for example
            out_dir = BASE_DIR + f"plots/{model_name}_epoch_inspection_{epoch:04d}"
            print(f"outdir: {out_dir}")
            plot_y_vs_yhat(
                y_true=y_true_1,
                y_pred=y_pred_1,
                epoch=epoch,
                out_dir=out_dir,
                prefix="val",
                model_name=model_name,
            )
            rollout_outdir = os.path.join(BASE_DIR, f"plots/{model_name}_epoch_inspection_{epoch:04d}_rollout")
            plot_rollout_inspection(
                model=model,
                traj_val=rollout_traj_val,          
                n_hist=n_hist,
                channels_to_predict=rollout_channels,
                example_idx=0,
                out_dir=rollout_outdir,
                channel_idx=0,
                x_index=rollout_info["X_len"] // 2,       
                t_index=n_hist + 50 if rollout_info["S_total"] > n_hist + 50 else rollout_info["S_total"] - 1,
                prefix="val",
            )


    elapsed = time.time() - t0
    best_val = min(val_losses); best_epoch = int(np.argmin(val_losses))
    return train_losses, val_losses, elapsed, best_val, best_epoch

def plot_results_table(summary_df: pd.DataFrame, title: str):
    if summary_df.empty:
        print("[plot] empty summary")
        return
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.axis('off')
    tbl = ax.table(cellText=np.round(summary_df.values, 4).tolist(),
                   colLabels=summary_df.columns.tolist(),
                   loc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.2)
    ax.set_title(title)
    plt.show()

def _ensure_summary(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    # If it's already summarized with needed keys:
    if {"system","horizon_steps","model","mean_mse"}.issubset(d.columns):
        if "ci95" not in d.columns: d["ci95"] = np.nan
        return d[["system","horizon_steps","model","mean_mse","ci95"]]

    # If it's raw:
    if "model" not in d.columns:
        d["model"] = "STU_Temporal→Spatial"
    if "horizon_steps" not in d.columns:
        if "step_ahead" in d.columns:
            d["horizon_steps"] = d["step_ahead"]
        else:
            d["horizon_steps"] = 1  # fallback

    out = (
        d.groupby(["system","horizon_steps","model"])["val_mse"]
         .agg(['mean','std','count']).reset_index()
         .rename(columns={"mean":"mean_mse","std":"std_mse","count":"repeats"})
    )
    out["sem_mse"] = out["std_mse"] / np.sqrt(out["repeats"]).where(out["repeats"]>1, np.nan)
    out["ci95"] = 1.96*out["sem_mse"]
    return out[["system","horizon_steps","model","mean_mse","ci95"]]

# @torch.no_grad()
# def rollout_entire_sequence(
#     model: torch.nn.Module,
#     traj: torch.Tensor,                 # (N, C_in, S, X)  (use X=1 if no spatial dim)
#     n_hist: int,
#     channels_to_predict: list[int],     # length = C_out
#     return_mse: bool = True,
# ):
#     """
#     Autoregressive rollout for all steps t = n_hist .. S-1, batched over N.
#     Returns predictions of shape (N, S-n_hist, C_out, X).
#     If return_mse and GT is available in traj, also returns mse_per_step (S-n_hist,).
#     """
#     assert traj.ndim == 4, "expected traj (N, C_in, S, X)"
#     N, C_in, S, X = traj.shape
#     C_out = len(channels_to_predict)
#     device = next(model.parameters()).device

#     # history buffer: last n_hist frames (N, n_hist, C_in, X)
#     hist = traj[:, :, :n_hist, :].permute(0, 2, 1, 3).contiguous()   # (N, n_hist, C_in, X)

#     # storage for predictions across time
#     preds = torch.empty((N, S - n_hist, C_out, X), dtype=traj.dtype, device='cpu')

#     # if model predicts a subset of channels, we need a (N, C_in, X) frame to update others
#     merge_needed = (C_out != C_in)

#     for t in range(S - n_hist):
#         # 1-step prediction for all N in parallel
#         y_next = model(hist.to(device))             # (N, C_out, X)
#         y_next_cpu = y_next.detach().cpu()
#         preds[:, t] = y_next_cpu

#         # build the next frame that becomes part of history
#         if not merge_needed:
#             # model predicts full state
#             next_frame = y_next_cpu                 # (N, C_in==C_out, X)
#         else:
#             # copy last GT frame to preserve non-predicted channels
#             base = traj[:, :, n_hist + t - 1, :].clone() if t > 0 else traj[:, :, n_hist - 1, :].clone()
#             # write predicted channels in place
#             base[:, channels_to_predict, :] = y_next_cpu
#             next_frame = base                       # (N, C_in, X)

#         # slide the history window: drop oldest, append next_frame
#         # hist: (N, n_hist, C_in, X)
#         hist = torch.cat([hist[:, 1:], next_frame.unsqueeze(1)], dim=1)
    
#     if return_mse:
#         # Align GT to preds: (N, S-n_hist, C_out, X)
#         gt = traj[:, channels_to_predict, n_hist:, :].permute(0, 2, 1, 3).contiguous()
#         # Average over N, C_out, X — keep horizon (time) axis = 1
#         mse_per_step = ((preds - gt)**2).mean(dim=(0, 2, 3))   # shape: (S-n_hist,)
#         return preds, mse_per_step
#     return preds

@torch.no_grad()
def plot_rollout_inspection(
    model: nn.Module,
    traj_val: torch.Tensor,          # (N_val, C_in, S, X) - כבר אחרי בחירת val_ids
    n_hist: int,
    channels_to_predict: list[int],  # באותו פורמט כמו ב-rollout_entire_sequence
    example_idx: int = 0,            # על איזו טרקטוריה ב-val להסתכל
    out_dir: str | None = None,
    channel_idx: int = 0,            # index בתוך channels_to_predict
    x_index: int | None = None,      # אם None -> X//2
    t_index: int | None = None,      # אם None -> אמצע הטווח של ה-rollout
    prefix: str = "val",
):
    """
    עושה rollout אוטורגרסיבי על traj_val, ומצייר:
      1) heatmap ל-y ול-y_hat (אחד ליד השני)
      2) u(x_fixed, t) לאורך הזמן: קו רציף ל-y, מקווקו ל-y_hat
      3) u(x, t_fixed) לאורך המרחב: קו רציף ל-y, מקווקו ל-y_hat
    """
    device = next(model.parameters()).device
    traj_val = traj_val.to(device)

    # --- rollout על ה-val ---
    preds, _ = rollout_entire_sequence(
        model, traj_val, n_hist=n_hist,
        channels_to_predict=channels_to_predict,
        return_mse=True,
    )
    preds = preds.cpu()  # (N_val, S_eff, C_out, X)

    # shapes
    N_val, C_in, S, X = traj_val.shape
    C_out = len(channels_to_predict)
    S_eff = S - n_hist     # מספר הצעדים שנחזו

    ex = int(example_idx)
    ch_out = int(channel_idx)
    assert 0 <= ex < N_val
    assert 0 <= ch_out < C_out

    if x_index is None:
        x_index = X // 2
    if t_index is None:
        t_index = n_hist + S_eff // 2
    x_index = int(x_index)
    t_index = int(t_index)
    assert 0 <= x_index < X
    assert n_hist <= t_index < S

    # ground truth aligned ל-rollout
    ch_in = channels_to_predict[ch_out]
    # (S_eff, X)
    u_true = traj_val[ex, ch_in, n_hist:, :].cpu().numpy()
    u_pred = preds[ex, :, ch_out, :].cpu().numpy()

    # -------------------------------------------------
    # 1) heatmaps: y ו-y_hat
    # -------------------------------------------------
    import matplotlib.pyplot as plt
    os.makedirs(out_dir or ".", exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)
    im0 = axes[0].imshow(u_true, aspect="auto", origin="lower")
    axes[0].set_title(f"{prefix} GT (traj {ex}, ch {ch_in})")
    axes[0].set_xlabel("x (space index)")
    axes[0].set_ylabel("t (time index, n_hist..)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(u_pred, aspect="auto", origin="lower")
    axes[1].set_title(f"{prefix} rollout pred")
    axes[1].set_xlabel("x (space index)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    if out_dir is not None:
        fpath = os.path.join(out_dir, f"{prefix}_traj{ex}_ch{ch_in}_heatmap.png")
        fig.savefig(fpath, dpi=150)
        plt.close(fig)
        print(f"[plot] saved {fpath}")
    else:
        plt.show()

    # -------------------------------------------------
    # 2) temporal slice: u(x_fixed, t)
    # -------------------------------------------------
    t_axis = np.arange(n_hist, S)                 # time indices ב-GT
    u_true_t = traj_val[ex, ch_in, n_hist:, x_index].cpu().numpy()
    u_pred_t = preds[ex, :, ch_out, x_index].cpu().numpy()

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(t_axis, u_true_t, label="y (true)")
    ax.plot(t_axis, u_pred_t, linestyle=":", label="y_hat (pred)")  # מקווקו
    ax.set_title(f"Temporal slice at x={x_index}")
    ax.set_xlabel("t (time index)")
    ax.set_ylabel("u(x, t)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if out_dir is not None:
        fpath = os.path.join(out_dir, f"{prefix}_traj{ex}_ch{ch_in}_temporal_slice_x{x_index}.png")
        fig.savefig(fpath, dpi=150)
        plt.close(fig)
        print(f"[plot] saved {fpath}")
    else:
        plt.show()

    # -------------------------------------------------
    # 3) spatial slice: u(x, t_fixed)
    # -------------------------------------------------
    # t_fixed שייך לאינדקס t_index; ב-preds זה t_index - n_hist
    true_x = traj_val[ex, ch_in, t_index, :].cpu().numpy()
    pred_x = preds[ex, t_index - n_hist, ch_out, :].cpu().numpy()
    x_axis = np.arange(X)

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(x_axis, true_x, label="y (true)")
    ax.plot(x_axis, pred_x, linestyle=":", label="y_hat (pred)")  # מקווקו
    ax.set_title(f"Spatial slice at t={t_index}")
    ax.set_xlabel("x (space index)")
    ax.set_ylabel("u(x, t)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if out_dir is not None:
        fpath = os.path.join(out_dir, f"{prefix}_traj{ex}_ch{ch_in}_spatial_slice_t{t_index}.png")
        fig.savefig(fpath, dpi=150)
        plt.close(fig)
        print(f"[plot] saved {fpath}")
    else:
        plt.show()

@torch.no_grad()
def rollout_entire_sequence(
    model: torch.nn.Module,
    traj: torch.Tensor,                 # (N, C_in, S, X)
    n_hist: int,
    channels_to_predict: list[int],
    return_mse: bool = True,
):
    """
    Autoregressive rollout for all steps t = n_hist .. S-1, batched over N.
    Returns predictions of shape (N, S-n_hist, C_out, X) on CPU.
    If return_mse and GT is available in traj, also returns mse_per_step (S-n_hist,).
    """
    assert traj.ndim == 4, "expected traj (N, C_in, S, X)"
    N, C_in, S, X = traj.shape
    C_out = len(channels_to_predict)

    device = next(model.parameters()).device
    # דואגים שה-traj יהיה על אותו device כמו המודל
    traj = traj.to(device)

    # history buffer: last n_hist frames (N, n_hist, C_in, X)
    hist = traj[:, :, :n_hist, :].permute(0, 2, 1, 3).contiguous()   # (N, n_hist, C_in, X)

    # storage for predictions across time – על CPU
    preds = torch.empty((N, S - n_hist, C_out, X),
                        dtype=traj.dtype, device='cpu')

    merge_needed = (C_out != C_in)

    for t in range(S - n_hist):
        # 1-step prediction (על אותו device כמו המודל)
        y_next = model(hist)                 # (N, C_out, X)

        # שומרים עותק ל-CPU לניתוח/גרף
        y_next_cpu = y_next.detach().cpu()
        preds[:, t] = y_next_cpu

        # frame הבא שנכנס להיסטוריה נשאר על ה-device (לא CPU!)
        if not merge_needed:
            # המודל חוזה את כל הערוצים
            next_frame = y_next.detach()     # (N, C_in==C_out, X) על device
        else:
            # שומרים ערוצים אחרים מה-GT
            if t > 0:
                base = traj[:, :, n_hist + t - 1, :].clone()
            else:
                base = traj[:, :, n_hist - 1, :].clone()
            base[:, channels_to_predict, :] = y_next
            next_frame = base                # (N, C_in, X) על device

        # מעדכנים היסטוריה – הכל על אותו device
        hist = torch.cat([hist[:, 1:], next_frame.unsqueeze(1)], dim=1)

    if return_mse:
        # GT מיושר ל-preds, ואז מעבירים ל-CPU
        gt = traj[:, channels_to_predict, n_hist:, :].permute(0, 2, 1, 3).contiguous()
        gt = gt.cpu()
        mse_per_step = ((preds - gt)**2).mean(dim=(0, 2, 3))   # (S-n_hist,)
        return preds, mse_per_step

    return preds


def benchmark_with_curves(
    systems_cfg: Dict[str, dict],
    n_hist: int,
    n_train: int,
    n_val: int,
    n_test: int,
    stu_cfg: dict,
    train_cfg: dict,
    seed: int = 123,
    fno_cfg: dict | None = None,   # <— NEW: pass to enable FNO baseline

):
    """Train a 1-step STU once per system, then compute AR curves."""
    set_seed(seed)
    df_rows_raw = []
    df_rows_curve = []

        
    for sys_name, cfg in systems_cfg.items():
        traj, info = load_pdebench_1d(cfg["path"])
        C_in, X_len = info["C_in"], info["X_len"]
        ch_pred = cfg.get("channels_to_predict", [0])
        C_out = len(ch_pred)

        # train_ids, val_ids = split_trajectories(traj, val_ratio=0.2, seed=seed)
        train_ids, val_ids, test_ids = split_trajectories_counts(traj, n_train=n_train, 
                                                                 n_val=n_val, n_test=None, 
                                                                 seed=seed)

        X_hist_tr, Y_next_tr = make_temporal_windows(
            traj[train_ids], n_hist=n_hist, step_ahead=1, channels_to_predict=ch_pred
        )

        X_hist_va, Y_next_va = make_temporal_windows(
            traj[val_ids], n_hist=n_hist, step_ahead=1, channels_to_predict=ch_pred
        )

        (Xtr, Ytr), (Xva, Yva) = (X_hist_tr, Y_next_tr), (X_hist_va, Y_next_va)


        encoder_kind = stu_cfg.get("temporal_encoder", "spectral").lower()
        if encoder_kind == "spatial_only":
            model = build_stacked_spatial_only(
                T=X_len, C_in=C_in, C_out=C_out, cfg=stu_cfg
    )
        else:
            model = STU_Temporal_then_Spatial1D(
                T=X_len, n_hist=n_hist, c_in=C_in, c_out=C_out,
                c_model=stu_cfg["C"], depth_time=stu_cfg["depth_time"],
                depth_space=stu_cfg["depth_space"], k_time=stu_cfg["k_time"],
                k_space=stu_cfg["k_space"], basis_cache=stu_cfg.get("basis_cache", "./basis_cache"),
                temporal_encoder=encoder_kind,
                use_channel_linear=stu_cfg.get("use_channel_linear", False),
                aggregate=stu_cfg.get("aggregate", "sum"),
            )

        
        params = param_count(model)

        tr_loss, va_loss, t_s, best_val, best_ep = train_model(
            model, Xtr, Ytr, Xva, Yva,
            epochs=train_cfg["epochs"],
            plot_every=train_cfg["plot_every"],
            batch_size=train_cfg["batch_size"], lr=train_cfg["lr"],
            amp=train_cfg.get("amp", True), verbose=True,
            device=DEVICE, model_name=encoder_kind,
            rollout_traj_val=traj[val_ids],
            rollout_channels=ch_pred,
            rollout_info=info,
        )


        # single-step record (keeps your current table happy)
        df_rows_raw.append({
            "system": sys_name,
            "horizon_steps": 1,
            "model": "STU_Temporal→Spatial",
            "temporal_encoder": stu_cfg["temporal_encoder"], 
            "repeat": 1,
            "val_mse": float(best_val), "best_epoch": int(best_ep),
            "train_time_s": float(t_s), "params": int(params),
            "C": int(stu_cfg["C"]), "depth_time": int(stu_cfg["depth_time"]),
            "depth_space": int(stu_cfg["depth_space"]),
            "k_time": int(stu_cfg["k_time"]), "k_space": int(stu_cfg["k_space"]),
            "n_hist": int(n_hist), "N_train": int(n_train), "N_val": int(n_val),
            "use_channel_linear": stu_cfg["use_channel_linear"], 
            "aggregate": stu_cfg["aggregate"]
        })

        
        # --- Multi-horizon curve on HELD-OUT trajectories only ---
        # For final paper numbers: prefer a *test* split here if you have it
        preds, mse_per_step = rollout_entire_sequence(
            model, traj[val_ids], n_hist, ch_pred, return_mse=True
        )
        H = np.arange(1, len(mse_per_step) + 1, dtype=int)
        curve_df = pd.DataFrame({
            "system": sys_name,
            "model": "STU_Temporal→Spatial",
            "horizon_steps": H,
            "mean_mse": mse_per_step.detach().cpu().numpy(),
            "ci95": np.nan,
            "split": "val",      # <— label which split the curve comes from
        })
        df_rows_curve.append(curve_df)

         # ============== FNO (optional) ==============
        if fno_cfg is not None:
            fno_model = build_fno_adapter(
                T=X_len, C_in=C_in, C_out=C_out, fno_cfg=fno_cfg
            )
            fno_params = param_count(fno_model)
            tr_loss, va_loss, t_f, best_val_f, best_ep_f = train_model(
                fno_model, X_hist_tr, Y_next_tr, X_hist_va, Y_next_va,
                epochs=train_cfg["epochs"], batch_size=train_cfg["batch_size"], lr=train_cfg["lr"],
                amp=train_cfg.get("amp", True), verbose=True, device=DEVICE, model_name="FNO",
                rollout_traj_val=traj[val_ids],
                rollout_channels=ch_pred,
                rollout_info=info,
            )
            df_rows_raw.append({
                "system": sys_name, "horizon_steps": 1, "model": "FNO",
                "temporal_encoder": "last_frame", "repeat": 1,
                "val_mse": float(best_val_f), "best_epoch": int(best_ep_f),
                "train_time_s": float(t_f), "params": int(fno_params),
                "C": int(fno_cfg.get("C", 64)), "depth_time": 0,
                "depth_space": 0, "k_time": 0, "k_space": int(fno_cfg.get("modes", 16)),
                "n_hist": int(n_hist), "N_train": int(n_train), "N_val": int(n_val)
            })
            
            preds_f, mse_per_step_f = rollout_entire_sequence(
                fno_model, traj[val_ids], n_hist, ch_pred, return_mse=True
            )
            df_rows_curve.append(pd.DataFrame({
                "system": sys_name, "model": "FNO",
                "horizon_steps": H,
                "mean_mse": mse_per_step_f.detach().cpu().numpy(),
                "ci95": np.nan, "split": "val",
            }))

    df_raw = pd.DataFrame(df_rows_raw)
    df_curve_all = pd.concat(df_rows_curve, ignore_index=True)

    # keep your old one-step summary, and also return the curve DF
    one_step_summary = (
        df_raw.groupby(["system","horizon_steps","model","temporal_encoder","use_channel_linear","aggregate"])
              .agg(mean_mse=("val_mse","mean"),
                   std_mse=("val_mse","std"),
                   repeats=("val_mse","count"),
                   mean_time_s=("train_time_s","mean"))
              .reset_index()
    )

    one_step_summary["sem_mse"] = one_step_summary["std_mse"] / np.sqrt(
        one_step_summary["repeats"]).where(one_step_summary["repeats"]>1, np.nan)
    one_step_summary["ci95"] = 1.96 * one_step_summary["sem_mse"]

    return df_raw, one_step_summary, df_curve_all

# =========================================================
# 7) Example benchmark config & run
# =========================================================
BENCH_CFG = {
    # TODO: channels_to_predict should be all channels
    "Burgers_Nu0.001": {
        "path": str(next(SAVE_DIR.glob("1D_Burgers_Sols_Nu0.001*.hdf5"))),
        "channels_to_predict": [0],   # predict the single channel
    },
    # "DiffSorption": {
    #     "path": str(next(SAVE_DIR.glob("1D_diff-sorp*.h5"))),
    #     "channels_to_predict": [0],   # first variable by default
    # },
}

# Model hyperparams
stu_cfg = {
    "C": 32,                 # latent width
    "depth_time": 2,         # temporal depth
    "depth_space": 4,        # spatial depth
    "k_time": 8,             # temporal modes
    "k_space": 24,            # spatial modes
    "basis_cache": BASE_DIR + "basis_cache",
    "temporal_encoder": "spatial_only", # can be: "spectral", "kernel", "spatial_only"
    "use_channel_linear": True,
    "aggregate": "sum",
    "pos_embed_cfg": {"kind":"grid"},
    "lift_cfg": {"kind": "mlp", "kernel_size": 5, "hidden": [64, 64], "norm": "group"},
}

# Training hyperparams
train_cfg = {
    "epochs": 100,
    "batch_size": 32,
    "lr": 1e-3,
    "amp": True,
    "plot_every": 1,
}

fno_cfg = {
    "C": 32,           # hidden width inside FNO
    "depth": 4,        # number of spectral layers
    "modes": 12,       # Fourier modes per layer
    # Optional toggles:
    # "pos_embed_grid": True,     # append our own grid channel
    # "lift_kind": "linear",      # our simple lift before FNO ("linear"|"mlp"|None)
    # "lift_kernel": 3,
}

# Data sampling
n_hist = 8         # number of past frames used as input
step_ahead = 1     # predict the very next frame
repeats = 1
n_train = 1000
n_val = 100
n_test = None

df_raw, df_summary_1step, df_curve = benchmark_with_curves(
    systems_cfg=BENCH_CFG,
    n_hist=n_hist, n_train=n_train, n_val=n_val, n_test=n_test,
    stu_cfg=stu_cfg, train_cfg=train_cfg, seed=123,
    fno_cfg=fno_cfg,           
    )

# tables & plots you already have keep working (now with a 'FNO' row/curve)
model_name = f'{stu_cfg["temporal_encoder"]}_ntrain{n_train}_hist{n_hist}'
report_results(df_raw, df_summary_1step, out_png=BASE_DIR + f"plots/{model_name}_stu_vs_fno_summary.png")
plot_loss_vs_horizon(df_curve, model_name, save_dir=BASE_DIR + "plots/", title_suffix="  |  STU vs FNO")

# =========================================================
"""
 bsub -q normal -gpu num=1:mode=exclusive_process -M 200G -n 32  -o /u/noamkoren/SVDNO/baselines/spectral/spatial_stu_1000_100_b32_burgers.txt python -u /u/noamkoren/SVDNO/baselines/spectral/stu.py
"""
