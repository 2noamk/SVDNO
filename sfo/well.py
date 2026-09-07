"""Adapter around The Well's official loader, preserving its trajectory splits."""

import hashlib
import json
import re
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .data import flatten_time, reduce_spatial, time_indices


class WellTrajectories(Dataset):
    def __init__(self, base_path, config, split):
        from the_well.data import WellDataset
        self.source = WellDataset(well_base_path=str(base_path), well_dataset_name=config["dataset_name"],
                                  well_split_name=split, use_normalization=False, full_trajectory_mode=True,
                                  n_steps_input=1, n_steps_output=1, max_rollout_steps=100000,
                                  return_grid=True, normalize_time_grid=False, boundary_return_type=None)
        self.config = config
        self.shape = tuple(config["target_shape"])
        self.dimension = len(self.shape)
        self.variables = config["variables"]
        self.input_frames = config.get("input_frames", 1)
        self.include_initial = config.get("include_initial_target", False)
        item = self.source[0]
        trajectory = torch.cat((item["input_fields"], item["output_fields"]), 0)
        if trajectory.shape[-1] != self.variables:
            raise ValueError("Well variable count differs from experiment contract")
        self.selected_times = time_indices(len(trajectory), config.get("time_selection", "all"))
        self.output_frames = len(self.selected_times) - (0 if self.include_initial else self.input_frames)
        if self.output_frames != config["expected_output_frames"]:
            raise ValueError("Well time horizon differs from experiment contract")
        self.constant_channels = item.get("constant_fields", torch.empty(0)).shape[-1] if "constant_fields" in item else 0
        self.scalar_channels = item.get("constant_scalars", torch.empty(0)).numel()
        required = set(config.get("required_constant_scalars", []))
        if not required.issubset(set(self.source.constant_scalar_names)):
            raise ValueError(f"Missing PDE parameters in inputs: {required - set(self.source.constant_scalar_names)}")
        self.parameter_names = {}
        for meaning, aliases in config.get('parameter_aliases', {}).items():
            found = set(aliases) & set(self.source.constant_scalar_names)
            if len(found) != 1:
                raise ValueError(f"Expected exactly one stored name for parameter {meaning}: {found}")
            stored = found.pop()
            self.parameter_names[meaning] = stored
            for file in self.source.files_paths:
                match = re.search(rf'{re.escape(meaning)}_([0-9.eE+\-]+)_', Path(file).name)
                if match is None:
                    raise ValueError(f"Cannot verify parameter alias {stored} against filename {file}")
                with h5py.File(file, 'r') as f:
                    value = np.asarray(f['scalars'][stored])
                    if not np.allclose(value, float(match.group(1)), rtol=1e-5):
                        raise ValueError(f"Stored parameter {stored} disagrees with {meaning} in filename")
        self.in_channels = self.input_frames * self.variables + self.constant_channels + self.scalar_channels
        self.out_channels = self.output_frames * self.variables
        self._raw_grid = item["space_grid"]
        raw_axes = [self._raw_grid[(0,) * axis + (slice(None),) + (0,) * (self.dimension - axis - 1) + (axis,)]
                    for axis in range(self.dimension)]
        self.coordinates = torch.from_numpy(reduce_spatial(self._raw_grid.numpy()[None], self.shape,
                                                           config.get("spatial_reduction", "cell_average"))[0].copy())
        for axis in range(self.dimension):
            vector = self.coordinates[(0,) * axis + (slice(None),) + (0,) * (self.dimension - axis - 1) + (axis,)]
            differences = torch.diff(vector)
            if not torch.all(differences > 0) or not torch.allclose(differences, differences.mean().expand_as(differences), atol=1e-6, rtol=2e-4):
                raise ValueError("Well grid is nonuniform; choose the official uniform variant")
        self.ids = [f"{split}/{Path(file).name}:{j}" for file, count in zip(self.source.files_paths, self.source.n_trajectories_per_file)
                    for j in range(count)]
        if len(self.ids) != len(self.source):
            raise ValueError("Expected exactly one full-trajectory item per source simulation")
        self.times = torch.cat((item["input_time_grid"], item["output_time_grid"]))[self.selected_times]
        self.metadata = {"layout": "well", "dataset_name": config["dataset_name"], "split": split,
                         "path": str(Path(base_path).resolve()), "samples": len(self),
                         "raw_spatial": list(trajectory.shape[1:-1]), "target_shape": self.shape,
                         "raw_coordinate_endpoints": [[float(x[0]), float(x[-1])] for x in raw_axes],
                         "raw_coordinate_spacings": [float(torch.diff(x).mean()) for x in raw_axes],
                         "raw_time": len(trajectory), "time_indices": self.selected_times.tolist(),
                         "times": self.times.tolist(), "output_frames": self.output_frames,
                         "variables": self.variables, "field_names": self.source.field_names,
                         "constant_scalar_names": self.source.constant_scalar_names,
                         "verified_parameter_aliases": self.parameter_names,
                         "files": [{"name": Path(f).name, "size": Path(f).stat().st_size,
                                    "mtime_ns": Path(f).stat().st_mtime_ns} for f in self.source.files_paths],
                         "include_initial_target": self.include_initial}

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        item = self.source[index]
        if not torch.equal(item["space_grid"], self._raw_grid):
            raise ValueError("Sample-varying grids require a different operator contract")
        times = torch.cat((item["input_time_grid"], item["output_time_grid"]))[self.selected_times]
        if not torch.allclose(times, self.times):
            raise ValueError("Sample-varying output times need time conditioning; do not silently mix them")
        data = torch.cat((item["input_fields"], item["output_fields"]), 0)[self.selected_times].numpy()
        data = reduce_spatial(data, self.shape, self.config.get("spatial_reduction", "cell_average"))
        inputs = [flatten_time(data[:self.input_frames])]
        if self.constant_channels:
            inputs.append(reduce_spatial(item["constant_fields"].numpy()[None], self.shape,
                                        self.config.get("spatial_reduction", "cell_average"))[0])
        if self.scalar_channels:
            params = item["constant_scalars"].numpy().reshape(-1)
            inputs.append(np.broadcast_to(params, (*self.shape, len(params))))
        x = np.concatenate(inputs, -1).astype(np.float32)
        y = flatten_time(data if self.include_initial else data[self.input_frames:])
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Nonfinite source Well data")
        return torch.from_numpy(x), torch.from_numpy(y)


def well_splits(base_path, config):
    parts = {split: WellTrajectories(base_path, config, split) for split in ("train", "valid", "test")}
    metadata = parts["train"]
    for part in parts.values():
        if part.in_channels != metadata.in_channels or part.out_channels != metadata.out_channels or not torch.equal(part.coordinates, metadata.coordinates):
            raise ValueError("Well train/validation/test schemas differ")
    manifest = {k: v.ids for k, v in parts.items()}
    # Official filenames can include split-specific suffixes; file checksums
    # and upstream split lineage remain required for provenance verification.
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        paths_a = {Path(x).resolve() for x in parts[a].source.files_paths}
        paths_b = {Path(x).resolve() for x in parts[b].source.files_paths}
        if paths_a & paths_b:
            raise ValueError("The same source file is used in two splits")
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    metadata.metadata["official_split_metadata"] = {k: dict(v.metadata) for k, v in parts.items() if k != "train"}
    return metadata, parts, {"sha256": digest, "ids": manifest, "policy": "official Well splits"}
