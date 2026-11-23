"""Compare the initial, translated and jointly refined hand on easy_01 frame 14."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "main"))
from refine import Fit, prepare_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="Exact easy_01 cache directory")
    args = parser.parse_args()
    work = args.work
    if work is None:
        markers = list(ROOT.glob("work*/easy_01/*/foundationpose.done"))
        if len(markers) != 1:
            parser.error("Pass --work with the cache path printed by the previous comparison.")
        work = markers[0].parent
    cfg = json.loads((ROOT / "main/config.json").read_text())
    anchor = json.loads((ROOT / "main/prompts/easy_01.json").read_text())["frame"]
    mesh = prepare_mesh(work / f"video_segmentation/masks/frame_{anchor:06}_masks/object/object.obj")
    frame = 14
    raw = Image.open(work / f"all_frames/{frame:06}.png").convert("RGB")
    width, height = raw.size
    sheet = Image.new("RGB", (width, 3 * (height + 24)))
    scores = []
    output = Path("/tmp/easy_01_hand_stages.png")

    @torch.no_grad()
    def snapshot(fit, label):
        ids = torch.tensor([frame], device=fit.device)
        hand = fit.state(ids)[0]
        alpha, _ = fit.render(hand.vertices, fit.hfaces)
        pred = alpha[0].cpu() >= 0.5
        obj, target = fit.obs.masks[frame]
        valid = ~obj | target
        union = ((pred | target) & valid).sum().item()
        score = ((pred & target) & valid).sum().item() / union if union else float("nan")
        panel = raw.copy()
        draw = ImageDraw.Draw(panel)
        xyz = hand.vertices[0].cpu().numpy()
        uvw = xyz[xyz[:, 2] > 0] @ K.T
        for x, y in uvw[:, :2] / uvw[:, 2:]:
            draw.point((x, y), fill="cyan")
        top = len(scores) * (height + 24)
        caption = f"{label}   hand IoU = {score:.3f}"
        ImageDraw.Draw(sheet).text((8, top + 4), caption, fill="white")
        sheet.paste(panel, (0, top + 24))
        scores.append(score)
        print(caption, flush=True)

    class DiagnosticFit(Fit):
        def find_candidates(self):
            # fit() calls this just before the joint stage and again before finger.
            snapshot(self, "After translation" if len(scores) == 1 else "After joint")
            return super().find_candidates()

    K = np.load(work / "K.npy")
    torch.manual_seed(cfg["seed"])
    fit = DiagnosticFit(ROOT, work, mesh, anchor, len(np.load(work / "foundationpose.npz")["poses"]), cfg)
    snapshot(fit, "Initial")
    fit.fit()
    if len(scores) != 3:
        raise RuntimeError("Unexpected refinement stage order")
    sheet.save(output)
    print(output)


if __name__ == "__main__":
    main()
