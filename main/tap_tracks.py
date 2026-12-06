"""Track automatically sampled object features in overlapping video windows."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, os.environ["TAPNET_DIR"])
from tapnet.torch import tapir_model


def window(model, work, paths, start, end):
    ids = np.arange(start, end)
    images = [cv2.imread(str(paths[i])) for i in ids]
    masks = []
    for i in ids:
        folder = work / "video_segmentation/masks" / f"frame_{i:06d}_masks"
        obj = cv2.imread(str(folder / "object.png"), 0)
        hand = cv2.imread(str(folder / "right_hand_0.png"), 0)
        masks.append((obj > 0) & (hand == 0))
    anchor = int(np.argmax([m.sum() for m in masks]))
    interior = cv2.erode(masks[anchor].astype(np.uint8), np.ones((3, 3), np.uint8))
    corners = cv2.goodFeaturesToTrack(cv2.cvtColor(images[anchor], cv2.COLOR_BGR2GRAY),
                                     32, 0.01, 4, mask=interior)
    if corners is None or len(corners) < 6:
        return None
    y, x = np.where(np.any(masks, axis=0))
    h, w = interior.shape
    left, right = max(0, x.min()-28), min(w, x.max()+29)
    top, bottom = max(0, y.min()-28), min(h, y.max()+29)
    scale = np.array([256/(right-left), 256/(bottom-top)], np.float32)
    offset = np.array([left, top], np.float32)
    xy = (corners[:, 0] - offset + 0.5) * scale
    queries = np.column_stack((np.full(len(xy), anchor), xy[:, 1], xy[:, 0]))
    clip = np.stack([cv2.resize(im[top:bottom, left:right], (256, 256)) for im in images])
    video = torch.from_numpy(clip[..., ::-1].copy()).cuda().float() / 127.5 - 1
    output = model(video[None], torch.as_tensor(queries[None], device="cuda", dtype=torch.float32))
    tracks = output["tracks"][0].cpu().numpy() / scale + offset - 0.5
    conf = ((-output["occlusion"]).sigmoid() * (-output["expected_dist"]).sigmoid())[0].cpu().numpy()
    tracks[:, anchor] = corners[:, 0]
    valid = np.isfinite(tracks).all(-1) & (conf >= 0.5)
    for j, mask in enumerate(masks):
        u, v = np.rint(np.nan_to_num(tracks[:, j])).astype(int).T
        valid[:, j] &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
        valid[:, j] &= mask[v.clip(0, h-1), u.clip(0, w-1)]
    valid &= valid[:, anchor, None]
    valid[:, anchor] = False
    point, frame = np.where(valid)
    return np.column_stack((np.full(len(frame), ids[anchor]), ids[frame],
                            corners[point, 0], tracks[point, frame], conf[point, frame],
                            point % 4 == 0))


@torch.inference_mode()
def main(work):
    checkpoint = os.getenv("BOOTSTAPIR_CHECKPOINT") or next(
        Path.home().rglob("bootstapir_checkpoint_v2.pt"), None)
    if not checkpoint:
        raise FileNotFoundError("Set BOOTSTAPIR_CHECKPOINT to bootstapir_checkpoint_v2.pt")
    model = tapir_model.TAPIR(pyramid_level=1)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.cuda().eval()
    paths = sorted((work / "all_frames").glob("*.png"))
    rows = []
    for start in range(0, len(paths)-1, 12):
        result = window(model, work, paths, start, min(start+25, len(paths)))
        if result is not None and len(result):
            rows.append(result)
        print("TAPIR", start, "/", len(paths), flush=True)
    if not rows:
        raise ValueError("No reliable object tracks")
    import tempfile
    with tempfile.NamedTemporaryFile(dir=work, delete=False) as tmp:
        np.save(tmp, np.concatenate(rows))
    os.replace(tmp.name, work / "tapir_v1.npy")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
