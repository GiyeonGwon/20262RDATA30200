"""Run the easy_01 fixed hand translation ablation using cached inputs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "main"))
from refine import Fit, prepare_mesh, write_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    name = "easy_01"
    work = args.work
    if work is None:
        markers = list(ROOT.glob("work*/easy_01/*/foundationpose.done"))
        if len(markers) != 1:
            parser.error("Specify --work with the cache used for check_hand_stages.py")
        work = markers[0].parent
    anchor = json.loads((ROOT / "main/prompts/easy_01.json").read_text())["frame"]
    cfg = json.loads((ROOT / "main/config.json").read_text())
    mesh = prepare_mesh(work / f"video_segmentation/masks/frame_{anchor:06}_masks/object/object.obj")
    count = len(list((ROOT / "data/easy_01/frames").glob("*.jpg")))
    torch.manual_seed(cfg["seed"])
    fit = Fit(ROOT, work, mesh, anchor, count, cfg)
    fit.fit(freeze_hand_translation=True)
    if torch.count_nonzero(fit.ht).item():
        raise RuntimeError("Hand translation changed during refinement")
    dest = ROOT / "experiments/fixed_hand_translation"
    write_results(ROOT, name, fit, mesh, work, dest=dest)
    baseline = json.loads((ROOT / "results/easy_01.json").read_text())
    with torch.no_grad():
        scores = [[], []]
        for ids in fit.chunks():
            verts = fit.state(ids)[0].vertices
            original = fit.tensor(np.asarray([baseline["mano"]["vertices"][i] for i in ids.tolist()]))
            masks = fit.obs.masks[ids.cpu()].to(fit.device)
            target = masks[:, 1]
            valid = ~masks[:, 0] | target
            for series, hand in zip(scores, (original, verts)):
                pred = fit.render(hand, fit.hfaces)[0] >= 0.5
                union = ((pred | target) & valid).sum((1, 2))
                iou = ((pred & target) & valid).sum((1, 2)) / union.clamp_min(1)
                series.extend(iou.masked_fill(~target.any((1, 2)), float("nan")).tolist())
        for label, series in zip(("Baseline", "Fixed"), scores):
            print(f"{label}: frame14={series[14]:.3f} median={np.nanmedian(series):.3f} p10={np.nanpercentile(series, 10):.3f}")
    print(dest)


if __name__ == "__main__":
    main()
