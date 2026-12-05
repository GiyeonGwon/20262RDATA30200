"""Initialize a complete OpenCV object trajectory with FoundationPose."""
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation, Slerp

from geometry import Renderer


def quality(pose, vertices, faces, renderer, mask, hand, depth, diameter):
    if not np.isfinite(pose).all() or pose[2, 3] <= 0:
        return 0., 0.
    tf = torch.as_tensor(pose, device=vertices.device, dtype=vertices.dtype)
    alpha, z = renderer((vertices @ tf[:3, :3].T + tf[:3, 3])[None], faces)
    silhouette = alpha[0].cpu().numpy() > .5
    z = z[0].cpu().numpy()
    hidden = silhouette & hand & ~mask & (depth > 0) & (depth < z)
    visible = silhouette & ~hidden
    fraction = visible.sum() / max(1, silhouette.sum())
    overlap = mask & visible
    valid = overlap & (depth > 0)
    iou = overlap.sum() / max(1, (mask | visible).sum())
    score = iou
    if valid.any():
        score *= np.exp(-np.median(abs(z[valid]-depth[valid])) / max(.01, diameter*.15))
    return fraction, score


@torch.no_grad()
def track(work, anchor, settings):
    sys.path.insert(0, str(Path.cwd()))
    from estimater import FoundationPose

    K = np.load(work/'K.npy').astype(np.float32)
    paths = sorted((work/'all_frames').glob('*.png'))
    def inputs(i):
        rgb = cv2.cvtColor(cv2.imread(str(paths[i])), cv2.COLOR_BGR2RGB)
        d = np.load(work/'depth'/f'{i:06}.npy').astype('float32')
        d[~np.isfinite(d) | (d < 0)] = 0
        folder = work/'video_segmentation/masks'/f'frame_{i:06}_masks'
        masks = [cv2.imread(str(folder/name), 0) > 0 for name in ('object.png','right_hand_0.png')]
        return rgb, d, *masks

    rgb, d, mask, hand = inputs(anchor)
    y, x = np.nonzero(mask & (d > 0))
    if len(x) < 16:
        raise ValueError('Anchor needs valid object depth')
    points = np.column_stack((x,y,np.ones_like(x))) @ np.linalg.inv(K).T * d[y,x,None]
    mesh = trimesh.load(work/'anchor_mesh/object/object.obj', force='mesh')
    span = np.linalg.norm(np.diff(np.percentile(points,[2,98],axis=0),axis=0))
    scale = float(span / np.linalg.norm(mesh.extents))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid anchor scale')
    mesh.apply_scale(scale)
    diameter = np.linalg.norm(mesh.extents)
    renderer = Renderer(SimpleNamespace(K=K, shape=d.shape), torch.device('cuda'))
    vertices = torch.as_tensor(mesh.vertices.copy(),device='cuda',dtype=torch.float32)
    faces = torch.as_tensor(mesh.faces.copy(),device='cuda',dtype=torch.int32)
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
                         mesh=mesh, debug=0, debug_dir=str(work/'fp_debug'), glctx=renderer.ctx)
    poses = np.tile(np.eye(4), (len(paths),1,1))
    source = np.full(len(paths),'hold',dtype='U12')
    poses[anchor] = est.register(K=K,rgb=rgb,depth=d,ob_mask=mask)
    if est.pose_last is None or quality(poses[anchor],vertices,faces,renderer,mask,hand,d,diameter)[1] <= 0:
        raise ValueError('FoundationPose anchor registration failed')
    source[anchor] = 'register'
    center_inv = torch.linalg.inv(est.get_tf_to_centered_mesh())
    hands = np.load(work/'hand.npz')
    H = np.tile(np.eye(4), (len(paths),1,1))
    H[:,:3,:3] = Rotation.from_rotvec(hands['pose'].reshape(-1,16,3)[:,0]).as_matrix()
    H[:,:3,3] = hands['centroid']
    def relative(i):
        return np.linalg.solve(H[i], poses[i])
    for direction in (1,-1):
        last = anchor
        bad = 0
        stable = 0
        for i in range(anchor+direction, len(paths) if direction==1 else -1, direction):
            rgb,d,mask,hand = inputs(i)
            prev = i-direction
            candidate = poses[prev]
            valid = (mask & (d>0)).sum() >= 16
            if valid:
                est.pose_last = torch.as_tensor(candidate,device='cuda',dtype=torch.float32) @ center_inv
                candidate = est.track_one(rgb=rgb,depth=d,K=K,iteration=2)
            visibility,score = quality(candidate,vertices,faces,renderer,mask,hand,d,diameter)
            observable = valid and visibility >= settings['min_visibility']
            accepted = observable and score >= settings['min_score']
            label = 'track'
            bad = bad+1 if observable and not accepted else 0
            if bad >= settings['retry_frames']:
                alternative = est.register(K=K,rgb=rgb,depth=d,ob_mask=mask)
                vis2,score2 = quality(alternative,vertices,faces,renderer,mask,hand,d,diameter)
                delta_rotation = poses[last, :3, :3].T @ alternative[:3, :3]
                turn = np.degrees(Rotation.from_matrix(delta_rotation).magnitude())
                max_turn = settings.get('reregister_degrees_per_frame', 25.0) * abs(i - last)
                large_turn = turn > max_turn
                margin = settings.get('reregister_large_turn_margin', 0.10) if large_turn else 0.0
                min_visibility = settings['min_visibility']
                min_score = settings['min_score']
                required_score = score + margin
                accept_registration = (
                    vis2 >= min_visibility and score2 >= min_score and score2 > required_score
                )
                decision = 'accepted' if accept_registration else 'rejected'
                print(
                    f'Re-registration frame={i} last={last} direction={direction:+d} '
                    f'decision={decision} turn={turn:.1f}deg turn_limit={max_turn:.1f}deg '
                    f'track_visibility={visibility:.4f} register_visibility={vis2:.4f} '
                    f'min_visibility={min_visibility:.4f} track_score={score:.4f} '
                    f'register_score={score2:.4f} min_score={min_score:.4f} '
                    f'score_gain={score2 - score:.4f} margin={margin:.4f} '
                    f'required_score_exclusive={required_score:.4f}',
                    flush=True,
                )
                if accept_registration:
                    candidate,accepted,label = alternative,True,'reregister'
                bad = 0
            if accepted:
                poses[i],source[i] = candidate,label
                gap = abs(i-last)
                stable_now = False
                if gap == 1:
                    delta = np.linalg.solve(relative(last),relative(i))
                    stable_now = (np.linalg.norm(delta[:3,3]) < diameter*.08 and
                                  Rotation.from_matrix(delta[:3,:3]).magnitude() < .15 and
                                  np.linalg.norm(H[i,:3,3]-(candidate[:3,:3]@mesh.centroid+candidate[:3,3])) < diameter*.7+.05)
                if 1 < gap <= settings['max_gap']+1:
                    rotations = Slerp([0,1],Rotation.from_matrix(poses[[last,i],:3,:3]))
                    for j in range(last+direction,i,direction):
                        if source[j]=='hold':
                            f = abs(j-last)/gap
                            poses[j,:3,:3] = rotations(f).as_matrix()
                            poses[j,:3,3] = (1-f)*poses[last,:3,3]+f*poses[i,:3,3]
                            source[j] = 'interpolate'
                last = i
                stable = stable+1 if stable_now else 0
            elif (stable >= 2 and abs(i-last)<=settings['max_gap'] and hand.any()
                  and np.isfinite(H[i]).all() and np.linalg.norm(H[i,:3,3]-H[prev,:3,3]) < diameter):
                poses[i],source[i] = H[i] @ relative(last),'hand'
            else:
                poses[i] = poses[last]
    if not np.isfinite(poses).all():
        raise ValueError('Nonfinite object pose')
    np.savez(work/'foundationpose.npz', poses=poses, scale=scale, source=source)


if __name__ == '__main__':
    import json
    track(Path(sys.argv[1]), int(sys.argv[2]), json.loads(sys.argv[3]))
