"""Invoked in the upstream MoGe-3 or HaPTIC environment."""
import os
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image


@torch.inference_mode()
def depth(images, work):
    from moge.model.v3 import MoGeModel
    model = MoGeModel.from_pretrained("Ruicheng/moge-3-vitl").eval().cuda()
    folder = work / "depth"
    folder.mkdir(exist_ok=True)
    cameras = []
    for path in images:
        rgb = np.asarray(Image.open(path).convert("RGB")).copy()
        h, w = rgb.shape[:2]
        output = model.infer(torch.from_numpy(rgb).cuda().permute(2, 0, 1).float() / 255)
        K = output["intrinsics"].cpu().numpy().reshape(3, 3)
        cameras.append(np.diag([w, h, 1]) @ K)
        z = output["depth"].cpu().numpy().reshape(h, w)
        valid = output["mask"].cpu().numpy().reshape(h, w) & np.isfinite(z) & (z > 0)
        np.save(folder / (path.stem + ".npy"), np.where(valid, z, 0).astype("float32"))
    K = np.median(cameras, axis=0)
    if not np.isfinite(K).all():
        raise ValueError("Invalid MoGe intrinsics")
    np.save(work / "K.npy", K.astype("float32"))


@torch.inference_mode()
def hand(images, work):
    # Keep upstream clip construction, learned depth integration and camera conversion.
    sys.path.insert(0, str(Path.cwd()))
    from demo import load_haptic_model, get_depth_by_weak2full, integrate_depth
    from haptic.datasets.seq2clip import Seq2Clip
    from haptic.utils.renderer import cam_crop_to_full_w_depth
    from manopth.manolayer import ManoLayer
    from nnutils import geom_utils, model_utils
    from torch.utils.data import DataLoader

    checkpoint = os.environ.get("HAPTIC_CKPT", "output/release/mix_all/checkpoints/last.ckpt")
    network = load_haptic_model(checkpoint, "cuda")
    mano_dir = Path(__file__).resolve().parents[1] / "mano_models"
    mano = ManoLayer(mano_root=str(mano_dir), side="right", use_pca=False, flat_hand_mean=True).cuda()
    boxes = []
    for p in images:
        mask = Image.open(work / f"video_segmentation/masks/frame_{p.stem}_masks/right_hand_0.png")
        boxes.append(mask.convert("L").getbbox() or (np.nan,)*4)
    boxes = np.asarray(boxes, dtype=float)
    idx = np.arange(len(images))
    valid = np.isfinite(boxes[:, 0])
    if not valid.any():
        raise ValueError("SAM3 detected no right hand")
    boxes = np.stack([np.interp(idx, idx[valid], col[valid]) for col in boxes.T], axis=1)
    F = len(images)
    seq = dict(img_dir=str(images[0].parent), imgname=[p.name for p in images],
               is_right=[True]*F, center=(boxes[:, :2]+boxes[:, 2:])/2,
               scale=(boxes[:, 2:]-boxes[:, :2])*0.015, focal=np.tile(np.load(work/"K.npy"), (F,1,1,1)),
               cTw=np.tile(np.eye(4), (F,1,1)), hand_pose=np.zeros((F,45)), hand_tsl=np.zeros((F,3)))
    length = network.cfg.MODEL.NUM_FRAMES
    overlap = int(length > 1)
    ds = Seq2Clip(network.cfg, seq, length, overlap, box_mode="box_size_same")
    outputs = {}
    for batch_i, batch in enumerate(DataLoader(ds, batch_size=1)):
        ids = ds.index_list[batch_i]
        batch = model_utils.to_cuda(batch, "cuda")
        pred = network(batch)
        intr, size = batch["intr"][0], batch["img_size"][0]
        center, box = batch["box_center"][0], batch["box_size"][0]
        if batch_i == 0:
            z0 = get_depth_by_weak2full(pred["pred_cam"][:1], intr[:1], size[:1], center[:1], box[:1])
        z0, z = integrate_depth(z0, pred)
        cam = cam_crop_to_full_w_depth(pred["pred_cam"], intr, size[:,1], size[:,0], center, box, z.squeeze(1))
        params = pred["pred_mano_params"]
        rot = torch.cat([params["global_orient"].reshape(-1,1,3,3),
                         params["hand_pose"].reshape(-1,15,3,3)], dim=1)
        aa = geom_utils.matrix_to_axis_angle(rot).reshape(-1,48)
        betas = params["betas"].reshape(-1,10)
        verts, _ = mano(aa, betas)
        centroids = verts.mean(1)/1000 + cam
        for j, frame in enumerate(ids):
            if frame not in outputs:
                outputs[frame] = [x[j].cpu().numpy() for x in (aa, betas, centroids)]
    pose, shape, centroid = map(np.stack, zip(*(outputs[i] for i in idx)))
    np.savez(work/"hand.npz", pose=pose, betas=np.median(shape, axis=0), centroid=centroid)


if __name__ == "__main__":
    torch.manual_seed(0)
    paths = sorted(Path(sys.argv[2]).glob("*.jpg"))
    {"depth": depth, "hand": hand}[sys.argv[1]](paths, Path(sys.argv[3]))
