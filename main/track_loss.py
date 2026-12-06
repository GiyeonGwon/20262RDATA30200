"""Attach TAPIR observations to visible surface points of the initial mesh."""
import numpy as np
import torch


class InsufficientTrackMatches(ValueError):
    """The clip lacks mesh correspondences for fitting and validation."""


class TrackLoss:
    def __init__(self, work, mesh, poses, scale, device):
        rows = np.load(work / "tapir_v1.npy")
        K = np.load(work / "K.npy")
        self.K = torch.as_tensor(K, device=device, dtype=torch.float32)
        samples = []
        for anchor in np.unique(rows[:, 0]).astype(int):
            group = rows[rows[:, 0] == anchor]
            uv, inverse = np.unique(group[:, 2:4], axis=0, return_inverse=True)
            R, t = poses[anchor, :3, :3], poses[anchor, :3, 3]
            rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(K).T @ R
            origin = -R.T @ t / scale
            xyz, idx, _ = mesh.ray.intersects_location(
                np.tile(origin, (len(uv), 1)), rays, multiple_hits=False)
            if not len(idx):
                continue
            surface = np.full((len(uv), 3), np.nan)
            surface[idx] = xyz
            samples.append(np.column_stack((group[:, 1], surface[inverse.reshape(-1)], group[:, 4:])))
        data = np.concatenate(samples) if samples else np.empty((0, 8))
        data = data[np.isfinite(data).all(1)]
        if not np.any(data[:, 7] == 0) or not np.any(data[:, 7] == 1):
            raise InsufficientTrackMatches("TAPIR needs mesh matches for fitting and validation")
        self.data = torch.as_tensor(data, dtype=torch.float32, device=device)

    def errors(self, ids, R, t, scale, validation):
        rows = self.data
        selected = (rows[:, 7] == int(validation)) & (rows[:, 0] >= ids[0]) & (rows[:, 0] <= ids[-1])
        rows = rows[selected]
        i = rows[:, 0].long() - ids[0]
        xyz = (R[i] @ (scale * rows[:, 1:4]).unsqueeze(-1)).squeeze(-1) + t[i]
        uvz = xyz @ self.K.T
        uv = uvz[:, :2] / uvz[:, 2:].clamp_min(1e-5)
        return i, torch.linalg.vector_norm(uv - rows[:, 4:6], dim=1), rows[:, 6]

    def loss(self, ids, R, t, scale):
        i, error, weight = self.errors(ids, R, t, scale, False)
        robust = torch.log1p((error / 4).square())
        totals = t.new_zeros(len(ids)).index_add(0, i, weight * robust)
        counts = t.new_zeros(len(ids)).index_add(0, i, weight)
        return (totals / counts.clamp_min(6)).sum()
