"""Temporal Gaussian smoothing of the per-frame hand estimate."""
import math

import torch


def smooth_time(x, sigma):
    """Gaussian filter along the first (time) axis, repeating the end frames."""
    radius = int(math.ceil(3 * sigma))
    k = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (k / sigma) ** 2)
    k = k / k.sum()
    padded = torch.cat([x[:1].expand(radius, *x.shape[1:]), x, x[-1:].expand(radius, *x.shape[1:])])
    return (padded.unfold(0, len(k), 1) * k).sum(-1)


def smooth_rotations(R, sigma):
    """Average rotation matrices over time and project back to the nearest rotation."""
    U, _, Vt = torch.linalg.svd(smooth_time(R, sigma))
    sign = torch.linalg.det(U @ Vt)
    D = torch.ones(U.shape[:-1], device=R.device, dtype=R.dtype)
    D[..., -1] = sign
    return (U * D[..., None, :]) @ Vt
