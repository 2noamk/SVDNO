"""Reproducible single-seed runner. No scheduler or cluster assumptions."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import socket
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import open_dataset, split_trajectories, validate_domain
from .metrics import relative_l2, per_sample_metrics
from .model import SFO


def atomic_json(path, obj):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_checkpoint(path, state):
    temporary = Path(str(path) + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


class LegacyAdapter(torch.nn.Module):
    def __init__(self, dataset, config):
        super().__init__()
        if dataset.dimension == 1:
            from stu1d_mlp import STU1d as Legacy
            grid_size = dataset.shape[0]
        elif dataset.dimension == 2:
            from stu2d_mlp import STU2d as Legacy
            grid_size = dataset.shape
        else:
            raise ValueError("Legacy comparison is limited to the audited 1D/2D paths")
        self.core = Legacy(in_channel=dataset.in_channels, out_dim=dataset.out_channels,
                           num_eigenfunc=config["rank"], lifting_dim=config["width"],
                           H=1, N_H=1, grid_size=grid_size, grid_range=1.,
                           kernel_layers=config["depth"], device="cpu")

    def forward(self, x, coordinates):
        return self.core(x)


class FNOAdapter(torch.nn.Module):
    def __init__(self, dataset, config):
        super().__init__()
        from baselines.fno.fno import FNO1d, FNO2d, FNO3d
        args = dict(in_channels=dataset.in_channels + dataset.dimension,
                    out_channels=dataset.out_channels, width=config.get("width", 64), initial_step=1)
        if dataset.dimension == 1:
            self.core = FNO1d(**args, modes=config.get("modes", 16))
        elif dataset.dimension == 2:
            self.core = FNO2d(**args, modes1=config.get("modes", 12), modes2=config.get("modes", 12))
        elif dataset.dimension == 3:
            modes = config.get('modes', 8)
            self.core = FNO3d(dataset.in_channels, modes, modes, modes, config.get('width',20), initial_step=1)
            self.core.fc2 = torch.nn.Linear(128, dataset.out_channels)
            # The supplied 3D FNO declares these modules but never calls them.
            # Do not count or optimize unused parameters in the new benchmark.
            for i in range(4):
                delattr(self.core, f'bn{i}')
        else:
            raise ValueError("Expected one to three spatial dimensions")

    def forward(self, x, coordinates):
        grid = coordinates.unsqueeze(0).expand(x.shape[0], *coordinates.shape)
        return self.core(x, grid).reshape(*x.shape[:-1], -1)


def build_model(dataset, config, variant="sfo"):
    if variant == "legacy":
        return LegacyAdapter(dataset, config["model"])
    if variant == "fno":
        return FNOAdapter(dataset, config.get("fno", {}))
    if variant == 'svdno':
        from .svdno import SVDNOAdapter
        return SVDNOAdapter(dataset, config['svdno'], config['domain'])
    if variant == 'mamba':
        from .mamba import MambaGalerkinAdapter
        return MambaGalerkinAdapter(dataset, config['mamba'])
    if variant == 'unet':
        from .baselines import UNetAdapter
        return UNetAdapter(dataset, config.get('unet', {}), config['domain']['boundaries'])
    if variant not in ('sfo', 'radial'):
        raise ValueError(f'Unknown model variant {variant}')
    model = copy.deepcopy(config["model"])
    if variant == "radial":
        model["directional_pairs"] = 0
    return SFO(dataset.in_channels, dataset.out_channels, dataset.dimension,
               config["domain"]["lengths"], config["domain"]["boundaries"], **model)


def identity_normalization(dataset, device):
    return {"x_mean": torch.zeros(dataset.in_channels, device=device),
            "x_std": torch.ones(dataset.in_channels, device=device),
            "y_mean": torch.zeros(dataset.out_channels, device=device),
            "y_std": torch.ones(dataset.out_channels, device=device)}


def fit_normalization(subset, dataset, device):
    # Statistics exclusively from training trajectories, in float64. Output
    # statistics are per physical variable, shared across prediction times.
    means = [torch.zeros(dataset.in_channels, dtype=torch.float64),
             torch.zeros(dataset.variables, dtype=torch.float64)]
    m2 = [torch.zeros_like(x) for x in means]
    counts = [0, 0]
    for x, y in subset:
        for i, value in enumerate((x.reshape(-1, dataset.in_channels), y.reshape(-1, dataset.variables))):
            value = value.double()
            n = value.shape[0]
            avg = value.mean(0)
            delta = avg - means[i]
            total = counts[i] + n
            m2[i] += ((value - avg) ** 2).sum(0) + delta ** 2 * counts[i] * n / total
            means[i] += delta * n / total
            counts[i] = total
    stds = [(v / n).sqrt().clamp_min(1e-6) for v, n in zip(m2, counts)]
    return {"x_mean": means[0].float().to(device), "x_std": stds[0].float().to(device),
            "y_mean": means[1].float().repeat(dataset.output_frames).to(device),
            "y_std": stds[1].float().repeat(dataset.output_frames).to(device)}


def predict(model, x, coordinates, normalization):
    out = model((x - normalization["x_mean"]) / normalization["x_std"], coordinates)
    return out * normalization["y_std"] + normalization["y_mean"]


def objective_scores(pred, target, normalization, training):
    objective = training.get('objective', 'relative_l2')
    if objective == 'relative_l2':
        return relative_l2(pred, target)
    if objective == 'standardized_mse':
        return ((pred-target)/normalization['y_std']).square().flatten(1).mean(1)
    raise ValueError(f'Unknown supervised objective: {objective}')


def training_loss(model, pred, target, normalization, training):
    scores = objective_scores(pred, target, normalization, training)
    supervised = scores.sum() if training.get('loss_reduction', 'sum') == 'sum' else scores.mean()
    auxiliary = model.auxiliary_loss() if hasattr(model, 'auxiliary_loss') else pred.new_zeros(())
    return supervised + auxiliary, supervised, auxiliary


class Persistence(torch.nn.Module):
    def __init__(self, dataset):
        super().__init__()
        self.variables, self.history, self.frames = dataset.variables, dataset.input_frames, dataset.output_frames

    def forward(self, x, coordinates):
        return x[..., (self.history-1)*self.variables:self.history*self.variables].repeat(*([1]*(x.ndim-1)), self.frames)


@torch.no_grad()
def evaluate(model, loader, dataset, normalization, device, detailed=False, training=None):
    model.eval()
    total, objective_total, seen = 0., 0., 0
    rows = {}
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = predict(model, x, dataset.coordinates.to(device), normalization)
        scores = relative_l2(pred, y)
        total += scores.double().sum().item()
        objective_total += objective_scores(pred, y, normalization, training or {}).double().sum().item()
        seen += len(x)
        if detailed:
            metrics = per_sample_metrics(pred, y, dataset.variables,
                                         dataset.input_frames if dataset.include_initial else 0,
                                         temporal=getattr(dataset, 'temporal', True))
            for name, value in metrics.items():
                rows.setdefault(name, []).extend(value.double().cpu().tolist())
    if seen != len(loader.dataset) or seen == 0:
        raise RuntimeError("Evaluation dropped or duplicated examples")
    result = {"relative_l2_percent": 100 * total / seen, "examples": seen,
              "supervised_objective": objective_total / seen}
    if detailed:
        result["metrics"] = {}
        for name, values in rows.items():
            finite = [x for x in values if np.isfinite(x)]
            scale = 100 if "relative_l2" in name else 1
            result["metrics"][name] = {"mean": float(np.mean(finite) * scale) if finite else None,
                                       "valid_examples": len(finite), "undefined_examples": seen - len(finite),
                                       "units": "percent" if scale == 100 else "original field units"}
        result["per_example_relative_l2_percent"] = [100 * x for x in rows["relative_l2"]]
    return result


def environment_metadata():
    def git(*args):
        proc = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else None
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "cuda": torch.version.cuda, "git_commit": git("rev-parse", "HEAD"),
            "git_status": git("status", "--short"),
            "git_diff_sha256": hashlib.sha256((git("diff") or "").encode()).hexdigest(),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}


def source_fingerprint():
    root = Path(__file__).resolve().parents[1]
    paths = list((root / 'sfo').glob('*.py')) + list(root.glob('stu*_mlp*.py'))
    paths += list((root / 'baselines' / 'fno').glob('*.py'))
    paths += list((root / 'baselines' / 'unet').glob('*.py'))
    paths += list((root / 'sfo' / 'vendor').rglob('*.py'))
    paths += [root/'svd1d.py', root/'svd2d.py']
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run(config, data_path, output, seed=0, device="cpu", workers=0, variant="sfo", resume=False, dry_run=False, cache_root=None):
    config = copy.deepcopy(config)
    config['training'].update(config.get('training_by_variant', {}).get(variant, {}))
    output = Path(output)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if config.get("deterministic", True):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    if config["data"]["layout"] == "well":
        from .well import well_splits
        dataset, subsets, split_manifest = well_splits(data_path, config["data"])
    else:
        if cache_root:
            from .cache import load_cache
            dataset = load_cache(data_path, config['data'], cache_root)
        else:
            dataset = open_dataset(data_path, config["data"])
        subsets, split_manifest = split_trajectories(dataset, config["split"])
    validate_domain(dataset, config['domain'])
    model = build_model(dataset, config, variant).to(device)
    generator = torch.Generator().manual_seed(seed)
    optimizer_cfg = config["training"]
    loaders = {name: DataLoader(part, batch_size=optimizer_cfg["batch_size"], shuffle=name == "train",
                               generator=generator if name == "train" else None, num_workers=workers,
                               drop_last=False, pin_memory=str(device).startswith("cuda"))
               for name, part in subsets.items()}
    identity = identity_normalization(dataset, device)
    if dry_run:
        x, y = next(iter(DataLoader(subsets["train"], batch_size=1)))
        pred = predict(model, x.to(device), dataset.coordinates.to(device), identity)
        training_loss(model, pred, y.to(device), identity, optimizer_cfg)[0].backward()
        result = {"status": "preflight_only", "data": dataset.metadata, "split": split_manifest["sha256"],
                  "parameters": sum(p.numel() for p in model.parameters()), "input_shape": list(x.shape),
                  "output_shape": list(pred.shape), "finite_gradients": all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())}
        if not result["finite_gradients"]:
            raise FloatingPointError("Preflight gradient failure")
        return result
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".running"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, 'w') as stream:
            json.dump({'pid':os.getpid(), 'host':socket.gethostname(),
                       'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
                       'created_unix':time.time()}, stream)
    except FileExistsError as exc:
        raise RuntimeError("Run directory is already locked; inspect the process before removing a stale lock") from exc
    try:
        if (output / "result.json").exists() or ((output / "last.pt").exists() and not resume):
            raise FileExistsError("Run exists; use a new directory or --resume for an incomplete run")
        signature_data = {"config": config, "data": dataset.metadata, "split": split_manifest["sha256"], "variant": variant,
                          "source_sha256": source_fingerprint(), "torch": str(torch.__version__), "numpy": np.__version__}
        signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
        optimizer = torch.optim.Adam(model.parameters(), lr=optimizer_cfg["learning_rate"], weight_decay=optimizer_cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, optimizer_cfg["step_size"], optimizer_cfg["gamma"])
        start, best, best_percent = 0, float("inf"), float('inf')
        selection_key = ('supervised_objective' if optimizer_cfg.get('objective') == 'standardized_mse'
                         else 'relative_l2_percent')
        if resume:
            state = torch.load(output / "last.pt", map_location=device, weights_only=False)
            if state["signature"] != signature or state["seed"] != seed:
                raise ValueError("Resume config/data/split/seed differs from checkpoint")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            normalization = {k: v.to(device) for k, v in state["normalization"].items()}
            torch.set_rng_state(state["torch_rng"].cpu())
            if state["cuda_rng"] and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
            np.random.set_state(state["numpy_rng"])
            random.setstate(state["python_rng"])
            generator.set_state(state["loader_rng"].cpu())
            start = state['epoch'] + 1
            best = state.get('best_selection_value', state['best_validation_percent'])
            best_percent = state['best_validation_percent']
        else:
            normalization = fit_normalization(subsets["train"], dataset, device) if config.get("normalization") == "train_channel" else identity
            atomic_json(output / "config.json", config)
            atomic_json(output / "data.json", dataset.metadata)
            atomic_json(output / "split.json", split_manifest)
            atomic_json(output / "environment.json", environment_metadata())
        for epoch in range(start, optimizer_cfg["epochs"]):
            model.train()
            tic = time.perf_counter()
            train_sum, objective_sum, auxiliary_sum, count, batches = 0., 0., 0., 0, 0
            for x, y in loaders["train"]:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                pred = predict(model, x, dataset.coordinates.to(device), normalization)
                scores = relative_l2(pred, y)
                loss, supervised, auxiliary = training_loss(model, pred, y, normalization, optimizer_cfg)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training objective')
                loss.backward()
                if optimizer_cfg.get('grad_clip'):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), optimizer_cfg['grad_clip'], error_if_nonfinite=True)
                optimizer.step()
                train_sum += scores.detach().double().sum().item()
                objective_sum += objective_scores(pred.detach(), y, normalization, optimizer_cfg).double().sum().item()
                auxiliary_sum += auxiliary.detach().item()
                count += len(x)
                batches += 1
            scheduler.step()
            valid = evaluate(model, loaders["valid"], dataset, normalization, device, training=optimizer_cfg)
            improved = valid[selection_key] < best
            best = min(best, valid[selection_key])
            if improved:
                best_percent = valid['relative_l2_percent']
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "normalization": normalization, "epoch": epoch, "seed": seed, "signature": signature,
                     "best_selection_value": best,
                     "best_validation_percent": best_percent,
                     "selection_metric": selection_key, "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                     "numpy_rng": np.random.get_state(), "python_rng": random.getstate(), "loader_rng": generator.get_state()}
            if improved:
                save_checkpoint(output / "best.pt", state)
            save_checkpoint(output / "last.pt", state)
            row = {"epoch": epoch + 1, "train_relative_l2_percent": 100 * train_sum / count,
                   "validation_relative_l2_percent": valid["relative_l2_percent"],
                   "train_supervised_objective": objective_sum / count,
                   "train_auxiliary_loss": auxiliary_sum / batches,
                   "validation_supervised_objective": valid['supervised_objective'],
                   "selection_metric": selection_key,
                   "seconds": time.perf_counter() - tic, "next_learning_rate": scheduler.get_last_lr()[0]}
            with (output / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps(row), flush=True)
        last_valid = evaluate(model, loaders["valid"], dataset, normalization, device, True, optimizer_cfg)
        selected = torch.load(output / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(selected["model"])
        result = {"status": "completed", "seed": seed, "signature": signature, "variant": variant,
                  "source_sha256": signature_data['source_sha256'],
                  "name": config["name"], "parameters": sum(p.numel() for p in model.parameters()),
                  "real_scalar_parameters": sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters()),
                  "selected_epoch": selected["epoch"] + 1, "epochs": optimizer_cfg["epochs"],
                  "selection": f"minimum validation {selection_key}", "last_validation": last_valid,
                  "best_validation": evaluate(model, loaders["valid"], dataset, normalization, device, True, optimizer_cfg),
                  "test": evaluate(model, loaders["test"], dataset, normalization, device, True, optimizer_cfg) if "test" in loaders else None,
                  "test_note": "Independent test split" if "test" in loaders else "Paper 90/10 protocol has validation only; do not label it independent test error"}
        baseline_split = 'test' if 'test' in loaders else 'valid'
        if getattr(dataset, 'temporal', True):
            result['persistence'] = evaluate(Persistence(dataset), loaders[baseline_split], dataset, identity, device, True)
            result['persistence']['split'] = baseline_split
        else:
            total = torch.zeros(*dataset.shape, dataset.out_channels, dtype=torch.float64)
            for _, y in subsets['train']:
                total += y.double()
            class TrainingMean(torch.nn.Module):
                def forward(self, x, coordinates):
                    return (total / len(subsets['train'])).to(x).unsqueeze(0).expand(len(x), *total.shape)
            result['training_mean_target'] = evaluate(TrainingMean(), loaders[baseline_split], dataset, identity, device, True)
        atomic_json(output / "result.json", result)
        return result
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output", default="runs/preflight")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--variant", choices=["sfo", "radial", "legacy", "fno", "unet", "svdno", "mamba"], default="sfo")
    parser.add_argument('--cache-root', help='Use a verified cache prepared by sfo.cache; never build it silently during training')
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(json.loads(Path(args.config).read_text()), args.data_path, args.output,
                         args.seed, args.device, args.workers, args.variant, args.resume, args.dry_run, args.cache_root), indent=2))


if __name__ == "__main__":
    main()
