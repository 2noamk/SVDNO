"""Per-trajectory metrics in original field units; percentages only at reporting."""

import numpy as np
import torch
from scipy.stats import t


def relative_l2(pred, target):
    if pred.shape != target.shape or pred.ndim < 2:
        raise ValueError("Prediction/target shape mismatch")
    difference = torch.linalg.vector_norm((pred - target).reshape(pred.shape[0], -1), dim=1)
    denominator = torch.linalg.vector_norm(target.reshape(target.shape[0], -1), dim=1)
    if torch.any(denominator == 0):
        raise ValueError("Paper relative L2 is undefined for a zero target; report absolute error separately")
    result = difference / denominator
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite relative error")
    return result


def per_sample_metrics(pred, target, variables=1, input_frames_in_target=0, boundary_fraction=.1, temporal=True):
    result = {"relative_l2": relative_l2(pred, target),
              "absolute_linf": (pred - target).reshape(pred.shape[0], -1).abs().amax(1)}
    if pred.shape[-1] % variables:
        raise ValueError("Output channels must be time-major T*V")
    p = pred.reshape(*pred.shape[:-1], -1, variables)
    y = target.reshape_as(p)
    def optional_relative(pi, yi):
        den = yi.reshape(yi.shape[0], -1).norm(dim=1)
        num = (pi - yi).reshape(pi.shape[0], -1).norm(dim=1)
        return torch.where(den > 0, num / den, float('nan'))
    if temporal:
        result['final_time_relative_l2'] = optional_relative(p[..., -1, :], y[..., -1, :])
        result['last_half_relative_l2'] = optional_relative(p[..., p.shape[-2]//2:, :], y[..., y.shape[-2]//2:, :])
    if input_frames_in_target and p.shape[-2] > input_frames_in_target:
        result["future_relative_l2"] = optional_relative(p[..., input_frames_in_target:, :], y[..., input_frames_in_target:, :])
    for i in range(variables):
        # Component relative errors may be undefined (e.g. identically zero
        # velocity). Explicit NaN per sample; the aggregator counts omissions.
        pi, yi = p[..., i].reshape(p.shape[0], -1), y[..., i].reshape(y.shape[0], -1)
        den = yi.norm(dim=1)
        result[f"variable_{i}_relative_l2"] = torch.where(den > 0, (pi - yi).norm(dim=1) / den, float("nan"))
    shape = pred.shape[1:-1]
    mask = torch.zeros(shape, dtype=torch.bool, device=pred.device)
    for axis, n in enumerate(shape):
        width = max(1, int(n * boundary_fraction))
        low = [slice(None)] * len(shape)
        high = low.copy()
        low[axis], high[axis] = slice(0, width), slice(n - width, n)
        mask[tuple(low)] = True
        mask[tuple(high)] = True
    for name, region in (("boundary", mask), ("interior", ~mask)):
        if region.any():
            pi, yi = pred[:, region], target[:, region]
            den = yi.reshape(yi.shape[0], -1).norm(dim=1)
            num = (pi - yi).reshape(pi.shape[0], -1).norm(dim=1)
            result[f"{name}_relative_l2"] = torch.where(den > 0, num / den, float("nan"))
    return result


def confidence_interval(seed_results):
    values = np.asarray(seed_results, dtype=np.float64)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Need at least two finite, independent seed results")
    mean = values.mean()
    half = t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return {"mean": float(mean), "ci95_half_width": float(half), "seeds": len(values), "method": "Student t over training seeds"}
