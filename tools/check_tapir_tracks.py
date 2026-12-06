"""Check BootsTAPIR on a short clip using automatically selected object points."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from tapnet.torch import tapir_model


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=88)
    parser.add_argument("--end", type=int, default=104)
    args = parser.parse_args()
    paths = sorted((args.work / "all_frames").glob("*.png"))
    if not (0 <= args.start < args.end < len(paths)):
        parser.error(f"Invalid frame range for {len(paths)} cached frames")

    frame_ids = list(range(args.start, args.end + 1))
    images = [read_image(paths[i]) for i in frame_ids]
    masks = []
    for frame in frame_ids:
        folder = args.work / "video_segmentation" / "masks" / f"frame_{frame:06d}_masks"
        mask = cv2.imread(str(folder / "object.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != images[0].shape[:2]:
            raise ValueError(f"Missing or misaligned mask at {folder}")
        masks.append(mask > 0)

    rows, cols = np.where(np.any(masks, axis=0))
    if not len(rows):
        raise ValueError("Object masks are empty in this clip")
    height, width = masks[0].shape
    left, right = max(0, cols.min() - 28), min(width, cols.max() + 29)
    top, bottom = max(0, rows.min() - 28), min(height, rows.max() + 29)
    crop_width, crop_height = right - left, bottom - top
    crops = [image[top:bottom, left:right] for image in images]

    # Choose an early, visible reference before the suspected orientation change.
    anchor = int(np.argmax([mask.sum() for mask in masks[:3]]))
    interior = cv2.erode(masks[anchor].astype(np.uint8), np.ones((3, 3), np.uint8))
    corners = cv2.goodFeaturesToTrack(
        cv2.cvtColor(images[anchor], cv2.COLOR_RGB2GRAY),
        maxCorners=24, qualityLevel=0.01, minDistance=4, mask=interior,
    )
    if corners is None or len(corners) < 4:
        raise ValueError("Fewer than four textured points inside the anchor mask")

    side = 256
    scale = np.array([side / crop_width, side / crop_height], dtype=np.float32)
    offset = np.array([left, top], dtype=np.float32)
    xy = (corners[:, 0] - offset + 0.5) * scale
    query = np.column_stack((np.full(len(xy), anchor), xy[:, 1], xy[:, 0]))
    resized = np.stack([cv2.resize(crop, (side, side)) for crop in crops])
    video = torch.as_tensor(resized[None], device="cuda").float() / 127.5 - 1
    points = torch.as_tensor(query[None], device="cuda", dtype=torch.float32)
    model = tapir_model.TAPIR(pyramid_level=1)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model = model.cuda().eval()
    with torch.inference_mode():
        output = model(video, points)
        confidence = (
            (-output["occlusion"]).sigmoid() * (-output["expected_dist"]).sigmoid()
        )[0].cpu().numpy()
        tracks = output["tracks"][0].cpu().numpy() / scale + offset - 0.5

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Anchor {frame_ids[anchor]}, {len(corners)} points, cache {args.work}", flush=True)
    print("frame  confident  inside_object_mask")
    tile_width, tile_height = 360, 244
    columns = 4
    grid = Image.new("RGB", (columns * tile_width, ((len(crops) + 3) // 4) * tile_height))
    colors = [(63, 225, 255), (255, 202, 63), (255, 109, 160), (130, 255, 95)]
    for j, (frame, crop) in enumerate(zip(frame_ids, crops)):
        canvas = Image.fromarray(crop).resize((tile_width, tile_height - 24))
        draw = ImageDraw.Draw(canvas)
        confident = inside = 0
        for k, (x, y) in enumerate(tracks[:, j]):
            if not np.isfinite([x, y, confidence[k, j]]).all() or confidence[k, j] < 0.5:
                continue
            confident += 1
            xx, yy = round(float(x)), round(float(y))
            on_object = 0 <= xx < width and 0 <= yy < height and masks[j][yy, xx]
            inside += int(on_object)
            u, v = (x-left)*tile_width/crop_width, (y-top)*(tile_height-24)/crop_height
            color = colors[k % len(colors)] if on_object else (255, 70, 50)
            draw.ellipse((u-3, v-3, u+3, v+3), fill=color, outline="black")
            draw.text((u+4, v-5), str(k), fill=color, stroke_width=1, stroke_fill="black")
        col, row = j % columns * tile_width, j // columns * tile_height
        grid.paste(canvas, (col, row + 24))
        label = f"{frame}{' (anchor)' if j == anchor else ''} | confident {confident} | in mask {inside}"
        ImageDraw.Draw(grid).text((col + 6, row + 5), label, fill="white")
        print(f"{frame:5d}  {confident:9d}  {inside:18d}")

    grid.save(args.out / "hard_01_tapir.png")
    np.savez_compressed(args.out / "hard_01_tapir.npz", frame_ids=frame_ids,
                        anchor_frame=frame_ids[anchor], tracks_xy=tracks, confidence=confidence)


if __name__ == "__main__":
    main()
