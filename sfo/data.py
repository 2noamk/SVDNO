"""Lazy trajectory loaders with explicit spatial/time/variable contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Subset


def time_indices(length, selection):
    if selection == "all":
        return np.arange(length)
    if isinstance(selection, list):
        result = np.asarray(selection, dtype=int)
    else:
        count = selection["count"]
        if count < 2 or length < count or (length - 1) % (count - 1):
            raise ValueError(f"Cannot select {count} equally spaced endpoints from {length} frames")
        result = np.arange(0, length, (length - 1) // (count - 1))
    if len(result) < 1 or np.any(np.diff(result) <= 0) or result[0] < 0 or result[-1] >= length:
        raise ValueError("Time indices must be unique, increasing, and in range")
    return result


def reduce_spatial(data, target_shape, method):
    """Input T, spatial..., V; exact stride or block averages, never interpolation."""
    shape = data.shape[1:-1]
    if len(shape) != len(target_shape) or any(n % k for n, k in zip(shape, target_shape)):
        raise ValueError(f"Target grid {target_shape} must divide source grid {shape}")
    factors = [n // k for n, k in zip(shape, target_shape)]
    if method == "stride":
        return data[(slice(None), *(slice(None, None, r) for r in factors), slice(None))]
    if method != "cell_average":
        raise ValueError("spatial_reduction must be stride or cell_average")
    for axis, (n, r) in enumerate(zip(target_shape, factors), 1):
        new_shape = (*data.shape[:axis], n, r, *data.shape[axis + 1:])
        data = data.reshape(new_shape).mean(axis=axis + 1)
    return data


def flatten_time(data):
    """T, spatial..., V -> spatial..., (T*V), with time-major channel order."""
    data = np.moveaxis(data, 0, -2)
    return np.ascontiguousarray(data.reshape(*data.shape[:-2], -1), dtype=np.float32)


class PDETrajectoryDataset(Dataset):
    def __init__(self, path, config):
        self.path = str(Path(path).resolve())
        self.config = config
        self.layout = config["layout"]
        self.fields = config.get("fields", ["tensor"])
        self.shape = tuple(config["target_shape"])
        self.dimension = len(self.shape)
        with h5py.File(self.path, "r") as f:
            if self.layout == "groups":
                self.groups = sorted(k for k in f if isinstance(f[k], h5py.Group) and "data" in f[k])
                if not self.groups:
                    raise ValueError("No trajectory groups containing data")
                root = f[self.groups[0]]
                raw_shape = root["data"].shape
                self.raw_time, *self.raw_spatial, self.variables = raw_shape
                self.count = len(self.groups)
                coords = [np.array(root["grid"][name]) for name in "xyz"[:self.dimension]]
                times = np.array(root["grid"]["t"])
            elif self.layout in ("tensor", "fields"):
                raw_shape = f[self.fields[0]].shape
                if len(raw_shape) != self.dimension + 2:
                    raise ValueError("Expect source field axes (sample,time,spatial...)")
                self.count, self.raw_time, *self.raw_spatial = raw_shape
                self.variables = len(self.fields)
                for name in self.fields:
                    if f[name].shape != raw_shape:
                        raise ValueError(f"Field {name} shape mismatch")
                coords = [np.array(f[f"{name}-coordinate"]) for name in "xyz"[:self.dimension]]
                times = np.array(f["t-coordinate"])
            else:
                raise ValueError(f"Unsupported HDF5 layout {self.layout}")
        if self.variables != config["variables"]:
            raise ValueError(f"Expected {config['variables']} variables; file contains {self.variables}. Do not silently drop fields.")
        coordinate_time_count = len(times)
        unused_times = []
        if config.get('time_coordinate_policy') == 'prefix_if_one_extra' and len(times) == self.raw_time + 1:
            if not np.all(np.diff(times) > 0) or not np.allclose(np.diff(times),np.diff(times).mean(),rtol=2e-4,atol=1e-7):
                raise ValueError('The explicitly permitted extra time coordinate must follow a uniform increasing grid')
            unused_times = times[-1:].tolist()
            times = times[:self.raw_time]
        if len(self.raw_spatial) != self.dimension or len(times) != self.raw_time:
            raise ValueError("Coordinate/time metadata disagrees with stored tensor")
        if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
            raise ValueError("Nonfinite or unordered time coordinates")
        self.selected_times = time_indices(self.raw_time, config.get("time_selection", "all"))
        self.input_frames = config.get("input_frames", 1)
        self.include_initial = config.get("include_initial_target", True)
        if not 0 < self.input_frames < len(self.selected_times):
            raise ValueError("Need input history and at least one future target")
        self.output_frames = len(self.selected_times) - (0 if self.include_initial else self.input_frames)
        if config.get("expected_output_frames", self.output_frames) != self.output_frames:
            raise ValueError("Output horizon disagrees with experiment contract")
        self.times = times[self.selected_times]
        self._raw_coordinates = coords
        self._raw_times = times
        reduced_coords = []
        for x, raw_n, n in zip(coords, self.raw_spatial, self.shape):
            if len(x) != raw_n or raw_n % n:
                raise ValueError("Coordinates/grid do not match target resolution")
            if not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0):
                raise ValueError("Coordinates must be finite and increasing")
            if not np.allclose(np.diff(x), np.diff(x).mean(), rtol=2e-4, atol=1e-7):
                raise ValueError("FFT SFO requires a uniform grid; use an official uniform-grid dataset")
            r = raw_n // n
            reduced_coords.append(x[::r] if config.get("spatial_reduction", "stride") == "stride" else x.reshape(n, r).mean(1))
        self.coordinates = torch.from_numpy(np.stack(np.meshgrid(*reduced_coords, indexing="ij"), -1).astype(np.float32))
        self.in_channels = self.input_frames * self.variables
        self.out_channels = self.output_frames * self.variables
        self.ids = [f"{Path(self.path).name}:{g}" for g in (self.groups if self.layout == "groups" else range(self.count))]
        self.metadata = {"path": self.path, "file_size": Path(self.path).stat().st_size,
                         "file_mtime_ns": Path(self.path).stat().st_mtime_ns,
                         "layout": self.layout, "fields": self.fields, "raw_spatial": self.raw_spatial,
                         "raw_time": self.raw_time, "samples": self.count, "variables": self.variables,
                         "raw_time_coordinate_count":coordinate_time_count,
                         "unused_time_coordinates":unused_times,
                         "target_shape": self.shape, "time_indices": self.selected_times.tolist(),
                         "times": self.times.tolist(), "output_frames": self.output_frames,
                         "coordinate_endpoints": [[float(x[0]), float(x[-1])] for x in reduced_coords],
                         "raw_coordinate_endpoints": [[float(x[0]), float(x[-1])] for x in coords],
                         "raw_coordinate_spacings": [float(np.diff(x).mean()) for x in coords],
                         "include_initial_target": self.include_initial}

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        # Open inside each worker/read, avoiding inherited HDF5 handles. Load
        # selected times only, then release the file; never load the full corpus.
        with h5py.File(self.path, "r") as f:
            if self.layout == "groups":
                root = f[self.groups[index]]
                for name, expected in zip("xyz"[:self.dimension], self._raw_coordinates):
                    if not np.array_equal(np.asarray(root['grid'][name]), expected):
                        raise ValueError('Sample-varying grids require a different operator contract')
                if not np.array_equal(np.asarray(root['grid']['t']), self._raw_times):
                    raise ValueError('Sample-varying output times require time conditioning')
                data = np.asarray(root["data"][self.selected_times], dtype=np.float32)
            else:
                data = np.stack([np.asarray(f[name][index, self.selected_times], dtype=np.float32)
                                 for name in self.fields], -1)
        if data.shape != (len(self.selected_times), *self.raw_spatial, self.variables):
            raise ValueError(f"Trajectory {index} has inconsistent axes")
        if not np.all(np.isfinite(data)):
            raise ValueError(f"Nonfinite source data in trajectory {index}")
        data = reduce_spatial(data, self.shape, self.config.get("spatial_reduction", "stride"))
        x = flatten_time(data[:self.input_frames])
        y = flatten_time(data if self.include_initial else data[self.input_frames:])
        return torch.from_numpy(x), torch.from_numpy(y)


class DarcyDataset(Dataset):
    """Existing PDEBench steady Darcy task: coefficient field -> solution."""
    temporal = False

    def __init__(self, path, config):
        self.path, self.config = str(Path(path).resolve()), config
        self.shape, self.dimension = tuple(config['target_shape']), 2
        self.input_field = config.get('input_field', 'nu')
        self.target_field = config.get('target_field', 'tensor')
        with h5py.File(self.path, 'r') as f:
            a, y = f[self.input_field], f[self.target_field]
            self.target_has_time_axis = y.ndim == 4 and y.shape[1] == 1
            yshape = (y.shape[0], *y.shape[2:]) if self.target_has_time_axis else y.shape
            if a.ndim != 3 or tuple(a.shape) != tuple(yshape):
                raise ValueError('Expected Darcy coefficients N,X,Y and solution N,X,Y or N,1,X,Y')
            self.count, *raw = a.shape
            coords = [np.asarray(f[f'{axis}-coordinate']) for axis in 'xy']
        reduced = []
        for x, n, target in zip(coords, raw, self.shape):
            if len(x) != n or n % target or not np.isfinite(x).all() or not np.all(np.diff(x) > 0):
                raise ValueError('Darcy grid differs from the experiment contract')
            if not np.allclose(np.diff(x), np.diff(x).mean(), rtol=2e-4, atol=1e-7):
                raise ValueError('Darcy requires uniform coordinates')
            factor = n // target
            reduced.append(x[::factor] if config.get('spatial_reduction','stride') == 'stride' else x.reshape(target,factor).mean(1))
        self.coordinates = torch.from_numpy(np.stack(np.meshgrid(*reduced,indexing='ij'),-1).astype(np.float32))
        self.variables = self.in_channels = self.out_channels = self.input_frames = self.output_frames = 1
        self.include_initial = False
        self.ids = [f'{Path(self.path).name}:{i}' for i in range(self.count)]
        self.metadata = {'path':self.path,'layout':'darcy','temporal':False,'samples':self.count,
                         'file_size':Path(self.path).stat().st_size,'file_mtime_ns':Path(self.path).stat().st_mtime_ns,
                         'input_field':self.input_field,'target_field':self.target_field,
                         'raw_spatial':raw,'target_shape':self.shape,'variables':1,
                         'output_frames':1,'include_initial_target':False,
                         'raw_coordinate_endpoints':[[float(x[0]),float(x[-1])] for x in coords],
                         'raw_coordinate_spacings':[float(np.diff(x).mean()) for x in coords]}

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        with h5py.File(self.path,'r') as f:
            x = np.asarray(f[self.input_field][index], dtype=np.float32)
            y = np.asarray(f[self.target_field][index], dtype=np.float32)
        if self.target_has_time_axis:
            y = y[0]
        if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.all(x > 0):
            raise ValueError('Invalid Darcy field values')
        method = self.config.get('spatial_reduction','stride')
        x = reduce_spatial(x[None,...,None],self.shape,method)[0].copy()
        y = reduce_spatial(y[None,...,None],self.shape,method)[0].copy()
        return torch.from_numpy(x), torch.from_numpy(y)


def open_dataset(path, config):
    return DarcyDataset(path, config) if config['layout'] == 'darcy' else PDETrajectoryDataset(path, config)


def validate_domain(dataset, domain):
    """Reject a physical length inconsistent with either common grid convention.

    Accept N evenly spaced cell/periodic samples or N endpoint-including nodes.
    The latter are still treated as cell data by the model; record the gap.
    """
    info = dataset.metadata
    conventions = []
    if len(domain['lengths']) != dataset.dimension:
        raise ValueError('Domain dimensionality mismatch')
    for n, spacing, endpoints, length in zip(info['raw_spatial'], info['raw_coordinate_spacings'],
                                            info['raw_coordinate_endpoints'], domain['lengths']):
        if np.isclose(n * spacing, length, rtol=2e-4, atol=1e-6):
            conventions.append('cell-width or periodic-sample spacing')
        elif np.isclose(endpoints[1] - endpoints[0], length, rtol=2e-4, atol=1e-6):
            conventions.append('endpoint-including nodes; treated as cell values with a sampling discrepancy')
        else:
            raise ValueError(f'Physical domain length {length} disagrees with source grid extent {endpoints} and spacing {spacing}')
    info['coordinate_convention_check'] = conventions
    info['physical_domain'] = domain


def split_trajectories(dataset, config):
    n = len(dataset)
    order = np.arange(n)
    if config["policy"] == "paper_holdout":
        cut = int(n * .9)
        indices = {"train": order[:cut], "valid": order[cut:]}
    elif config["policy"] == "train_valid_test":
        order = np.random.default_rng(config.get("seed", 2026)).permutation(n)
        a, b = int(n * .8), int(n * .9)
        indices = {"train": order[:a], "valid": order[a:b], "test": order[b:]}
    else:
        raise ValueError("Unknown split policy")
    if any(len(v) == 0 for v in indices.values()):
        raise ValueError("Dataset is too small for requested splits")
    manifest = {k: [dataset.ids[i] for i in v] for k, v in indices.items()}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return {k: Subset(dataset, v.tolist()) for k, v in indices.items()}, {"sha256": digest, "ids": manifest}
