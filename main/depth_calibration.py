"""Align per-frame depth to the anchor using static background correspondences."""
import cv2
import numpy as np


def background(work, i):
    folder = work / f"video_segmentation/masks/frame_{i:06d}_masks"
    masks = [cv2.imread(str(folder / name), 0) for name in ("object.png", "right_hand_0.png")]
    return ~cv2.dilate((np.logical_or(*masks)).astype(np.uint8),
                       np.ones((21, 21), np.uint8)).astype(bool)


def calibrate(work, anchor, count):
    output = work / "depth_aligned"
    output.mkdir(exist_ok=True)
    raw = work / "depth"
    reference = np.load(raw / f"{anchor:06d}.npy")
    rgb_ref = cv2.imread(str(work / f"all_frames/{anchor:06d}.png")).astype(np.int16)
    bg_ref = background(work, anchor)
    scales = []
    for i in range(count):
        z = np.load(raw / f"{i:06d}.npy")
        rgb = cv2.imread(str(work / f"all_frames/{i:06d}.png")).astype(np.int16)
        valid = (bg_ref & background(work, i) & (z > 0) & (reference > 0)
                 & np.isfinite(z) & np.isfinite(reference)
                 & (np.max(np.abs(rgb-rgb_ref), axis=-1) <= 18))
        ratio = np.log(reference[valid] / z[valid])
        factor = 1.0
        if ratio.size >= max(512, z.size // 20):
            center = np.median(ratio)
            if np.median(np.abs(ratio-center)) < 0.06:
                factor = float(np.clip(np.exp(center), 0.8, 1.25))
        scales.append(factor)
        np.save(output / f"{i:06d}.npy", z * np.float32(factor))
    print("Depth alignment factor range", min(scales), max(scales), flush=True)


def depth_folder(work):
    return work / ("depth_aligned" if (work / "depth_alignment.done").exists() else "depth")
