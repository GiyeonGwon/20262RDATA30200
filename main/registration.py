"""Re-rank FoundationPose proposals with observed silhouette and depth."""
import numpy as np


def within_turn(proposals, reference, max_degrees):
    """Keep proposals whose rotation differs from reference by at most max_degrees."""
    trace = np.einsum("nij,ij->n", proposals[:, :3, :3], reference)
    angle = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    return proposals[angle <= max_degrees]


def register(est, K, rgb, depth, mask, evaluate, top_k, reference=None, max_degrees=180.):
    # An early return from register leaves previous hypotheses on the estimator.
    est.poses = None
    est.pose_last = None
    pose = est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask)
    if est.poses is None:
        return pose, 0., 0.
    ranked = est.poses if reference is not None else est.poses[:top_k]
    proposals = (ranked @ est.get_tf_to_centered_mesh()).detach().cpu().numpy()
    if reference is not None:
        # Search every hypothesis for a physically possible turn (symmetric shapes flip).
        proposals = within_turn(proposals, reference, max_degrees)[:4 * top_k]
        if not len(proposals):
            return pose, 0., 0.
    best = max(((candidate, *evaluate(candidate)) for candidate in proposals),
               key=lambda result: result[2])
    return best


def source_counts(sources):
    names, counts = np.unique(sources, return_counts=True)
    return dict(zip(names.tolist(), counts.tolist()))
