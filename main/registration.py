"""Re-rank FoundationPose proposals with observed silhouette and depth."""
import numpy as np


def register(est, K, rgb, depth, mask, evaluate, top_k):
    # An early return from register leaves previous hypotheses on the estimator.
    est.poses = None
    est.pose_last = None
    pose = est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask)
    if est.poses is None:
        return pose, 0., 0.
    centered = est.poses[:top_k] @ est.get_tf_to_centered_mesh()
    proposals = centered.detach().cpu().numpy()
    best = max(((candidate, *evaluate(candidate)) for candidate in proposals),
               key=lambda result: result[2])
    return best


def source_counts(sources):
    names, counts = np.unique(sources, return_counts=True)
    return dict(zip(names.tolist(), counts.tolist()))
