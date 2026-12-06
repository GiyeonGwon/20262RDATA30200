"""Run the DATA302 reconstruction from the project root or any working directory."""
import argparse
import hashlib
import fcntl
import shutil
import json
import os
from pathlib import Path
import subprocess
import sys

MAIN = Path(__file__).resolve().parent
ROOT = MAIN.parent
SUB = ROOT / "submodules"
RECON = SUB / "do-as-i-do/reconstruction"
COUNTS = dict(easy_01=131, easy_02=451, normal_01=321, normal_02=331,
              hard_01=601, hard_02=481)


def frames_for(name):
    frames = sorted((ROOT / "data" / name / "frames").glob("*.jpg"))
    if [p.name for p in frames] != [f"{i:06d}.jpg" for i in range(COUNTS[name])]:
        raise ValueError(f"{name}: expected {COUNTS[name]} consecutive JPEGs from 000000.jpg")
    return frames


def read_prompt(name, frames):
    path = MAIN / "prompts" / (name + ".json")
    if not path.exists():
        raise SystemExit(f"Record the allowed object point first: python main/run.py prompt --video {name}")
    p = json.loads(path.read_text())
    if not 0 <= p["frame"] < len(frames) or not p["points"]:
        raise ValueError(f"Invalid prompt: {path}")
    return p


def record_prompt(name, frames, index):
    import matplotlib.pyplot as plt
    if not 0 <= index < len(frames):
        raise ValueError("Anchor frame outside sequence")
    image = plt.imread(frames[index])
    plt.imshow(image)
    plt.title("Click inside the target OBJECT (avoid hand). Enter to save.")
    points = plt.ginput(n=-1, timeout=0)
    plt.close()
    if not points:
        raise SystemExit("No point selected")
    h, w = image.shape[:2]
    pixels = [[round(x), round(y)] for x, y in points]
    if any(not (0 <= x < w and 0 <= y < h) for x, y in pixels):
        raise SystemExit("Point outside frame; record the prompt again")
    prompt = {"frame": index, "points": pixels}
    path = MAIN / "prompts" / (name + ".json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(prompt) + "\n")


def call(cmd, cwd=ROOT, env=None):
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True, env=env)


def model(env_name, cwd, script, *args):
    cmd = ["conda", "run", "--no-capture-output", "-n", os.getenv("HOI_ENV_" + env_name.upper(), env_name),
           "python", script, *args]
    call(cmd, cwd, {**os.environ, "PYTHONHASHSEED": "0", "TAPNET_DIR": str(RECON / "modules/tapnet")})


SOURCES = [SUB/"FoundationPose/estimater.py", RECON/"modules/sam3/sam3",
           RECON/"modules/sam-3d-objects/generate_mesh_sam3d.py",
           SUB/"haptic/demo.py", SUB/"MoGe/moge/model/v3.py"]


def reuse_preprocessing(old, work, frames, anchor):
    import numpy as np
    from PIL import Image

    if old.parent.name != frames[0].parents[1].name:
        raise ValueError("Select the cache for the requested video")
    labels = ("frames", "masks", "depth", "hand", "mesh")
    for label in labels:
        if not (old / (label + ".done")).is_file():
            raise ValueError(f"Incomplete preprocessing: {label}")
    hand = np.load(old/"hand.npz")
    if len(hand["pose"]) != len(frames) or np.load(old/"K.npy").shape != (3,3):
        raise ValueError("Invalid cached hand sequence or intrinsics")
    for frame in frames:
        mask_dir = old/"video_segmentation/masks"/("frame_"+frame.stem+"_masks")
        files = [old/"all_frames"/(frame.stem+".png"), old/"depth"/(frame.stem+".npy"),
                 mask_dir/"object.png", mask_dir/"right_hand_0.png"]
        if any(not f.is_file() or not f.stat().st_size for f in files):
            raise ValueError(f"Missing cached data for {frame}")
    rgb = np.asarray(Image.open(frames[anchor]).convert("RGB"),dtype=float)
    cached = np.asarray(Image.open(old/"all_frames"/f"{anchor:06}.png").convert("RGB"),dtype=float)
    if rgb.shape != cached.shape or np.abs(rgb-cached).mean() > 5:
        raise ValueError("Cached anchor differs from input")
    mask_dir = old/"video_segmentation/masks"/f"frame_{anchor:06}_masks"
    if not (mask_dir/"object/object.obj").is_file() or not (old/"anchor_mesh/object/object.obj").is_file():
        raise ValueError("Anchor mesh missing")
    for name in ("all_frames","video_segmentation","depth","K.npy","hand.npz","anchor_mesh","video.mp4"):
        dest = work/name
        if dest.exists() and dest.resolve() != (old/name).resolve():
            raise ValueError(f"Cache conflict: {dest}")
        if not dest.exists():
            dest.symlink_to(old/name)
    tracks = old / "tapir_v1.npy"
    if tracks.is_file() and not (work / tracks.name).exists():
        (work / tracks.name).symlink_to(tracks)
    for label in labels:
        (work/(label+".done")).touch()
    print(f"Reusing preprocessing from {old}", flush=True)


def reconstruct(name, frames, work_root, config, reuse):
    prompt = read_prompt(name, frames)
    expected = SOURCES
    missing = [str(p.relative_to(ROOT)) for p in expected if not p.exists()]
    if missing:
        raise SystemExit("Missing model sources (see main/README.md): " + ", ".join(missing))
    # Each cache belongs to one input sequence, prompt, source revision and model setup.
    digest = hashlib.sha256(json.dumps([prompt, config], sort_keys=True).encode())
    for p in [*frames, *sorted(MAIN.glob("*.py")), ROOT / "mano_models/MANO_RIGHT.pkl"]:
        digest.update(p.read_bytes())
    for repo in [RECON.parent, *[p for p in sorted((RECON/"modules").iterdir()) if (p/".git").exists()],
                 SUB / "haptic", SUB / "MoGe", SUB/"FoundationPose"]:
        digest.update(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo))
    if reuse:
        digest.update(str(reuse.resolve()).encode())
    work = work_root / name / digest.hexdigest()[:16]
    work.mkdir(parents=True, exist_ok=True)
    if reuse:
        reuse_preprocessing(reuse.resolve(), work, frames, prompt["frame"])
    return run_stages(name, frames, work, prompt, config)


def run_stages(name, frames, work, prompt, config):
    def stage(label, function):
        mark = work / (label + ".done")
        if not mark.exists():
            print(f"[{name}] {label}", flush=True)
            function()
            mark.touch()
    video = work / "video.mp4"
    images = work / "all_frames"
    anchor = prompt["frame"]
    masks = work / "video_segmentation/masks"
    ref_masks = masks / f"frame_{anchor:06d}_masks"
    def prepare():
        images.mkdir(exist_ok=True)
        call(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "30", "-start_number", "0",
              "-i", frames[0].parent / "%06d.jpg", "-start_number", "0", images / "%06d.png"])
        call(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "30", "-i", images / "%06d.png",
              "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", video])
    stage("frames", prepare)
    def segment():
        for label, args in [("object", ["--points", ";".join(f"{x},{y}" for x,y in prompt["points"]),
                                        "--point_labels", ";".join(["1"]*len(prompt["points"]))]),
                            ("right_hand_0", ["--text", "right hand"])]:
            model("sam3", RECON / "scripts", "run_sam3_video.py", "--video", video, "--frame_idx",
                  anchor, "--obj_id", label, *args)
            for i in range(len(frames)):
                if not (masks / f"frame_{i:06d}_masks" / (label + ".png")).is_file():
                    raise ValueError(f"SAM3 missing {label} mask at {i}")
    stage("masks", segment)
    stage("depth", lambda: model("moge3", SUB / "MoGe", MAIN / "initialize.py",
                                  "depth", frames[0].parent, work))
    stage("hand", lambda: model("haptic", SUB / "haptic", MAIN / "initialize.py",
                                 "hand", frames[0].parent, work))
    def reconstruct_anchor():
        # The upstream generator reconstructs every PNG in masks_dir. Expose
        # only the object there, then publish its asset/layout for Fast-SAM3D.
        isolated = work / "anchor_mesh"
        isolated.mkdir(exist_ok=True)
        shutil.copy2(ref_masks / "object.png", isolated / "object.png")
        model("sam3d", RECON / "modules/sam-3d-objects", "generate_mesh_sam3d.py",
              "--image_path", images / f"{anchor:06d}.png", "--masks_dir", isolated)
        shutil.copytree(isolated / "object", ref_masks / "object", dirs_exist_ok=True)
        shutil.copy2(isolated / "layout.json", ref_masks / "layout.json")
    stage("mesh", reconstruct_anchor)
    if config.get("align_background_depth"):
        from depth_calibration import calibrate
        stage("depth_alignment", lambda: calibrate(work, anchor, len(frames)))
    stage("foundationpose", lambda: model("foundationpose", SUB/"FoundationPose",
          MAIN/"track_pose.py", work, anchor, json.dumps(config["tracking"])))
    refine_cached(name, work, anchor, config)


def refine_cached(name, work, anchor, config):
    if config.get("tapir_weight", 0) and not (work / "tapir_v1.npy").exists():
        model("tapnet", ROOT, MAIN / "tap_tracks.py", work.resolve())
    from refine import solve

    mesh = work / f"video_segmentation/masks/frame_{anchor:06d}_masks/object/object.obj"
    print(f"[{name}] Refining hand and object poses", flush=True)
    solve(ROOT, name, work, mesh, anchor, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "prompt", "run"], default="run", nargs="?")
    parser.add_argument("--video", choices=COUNTS)
    parser.add_argument("--frame", type=int, default=0, help="Reference frame for prompt collection")
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--reuse-preprocessing", type=Path, help="Completed cache for this video and prompt")
    parser.add_argument("--refine-cache", type=Path, help="Run only refinement using a completed cache")
    args = parser.parse_args()
    if args.refine_cache and (args.action != "run" or not args.video or args.reuse_preprocessing):
        parser.error("--refine-cache requires run --video and cannot be combined with --reuse-preprocessing")
    if args.reuse_preprocessing and not args.video:
        parser.error("--reuse-preprocessing requires --video")
    config = json.loads((MAIN / "config.json").read_text())
    if args.action == "prompt" and not args.video:
        parser.error("prompt requires --video")
    for name in ([args.video] if args.video else COUNTS):
        frames = frames_for(name)
        if args.action == "check":
            print(f"{name}: {len(frames)} frames")
        elif args.action == "prompt":
            record_prompt(name, frames, args.frame)
        else:
            args.work.mkdir(parents=True, exist_ok=True)
            ignore = args.work / ".gitignore"
            if not ignore.exists():
                ignore.write_text("*\n")
            with (args.work / (name + ".lock")).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if args.refine_cache:
                    cache = args.refine_cache.resolve()
                    if cache.parent.name != name or not (cache / "foundationpose.done").is_file():
                        parser.error("--refine-cache must point to a completed FoundationPose cache for --video")
                    refine_cached(name, cache, read_prompt(name, frames)["frame"], config)
                else:
                    reconstruct(name, frames, args.work.resolve(), config, args.reuse_preprocessing)
    if args.action == "check":
        print("MANO:", (ROOT / "mano_models/MANO_RIGHT.pkl").is_file())
        for p in SOURCES:
            print("ready" if p.exists() else "missing", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
