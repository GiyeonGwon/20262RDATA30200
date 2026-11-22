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


def reconstruct(name, frames, work_root, config):
    prompt = read_prompt(name, frames)
    expected = [RECON/"modules/Fast-SAM3D/track_object.py", RECON/"modules/sam3/sam3",
                RECON/"modules/sam-3d-objects/generate_mesh_sam3d.py", RECON/"modules/tapnet",
                SUB/"haptic/demo.py", SUB/"MoGe/moge/model/v3.py"]
    missing = [str(p.relative_to(ROOT)) for p in expected if not p.exists()]
    if missing:
        raise SystemExit("Missing model sources (see main/README.md): " + ", ".join(missing))
    # Each cache belongs to one input sequence, prompt, source revision and model setup.
    digest = hashlib.sha256(json.dumps([prompt, config], sort_keys=True).encode())
    for p in [*frames, *sorted(MAIN.glob("*.py")), ROOT / "mano_models/MANO_RIGHT.pkl"]:
        digest.update(p.read_bytes())
    for repo in [RECON.parent, *[p for p in sorted((RECON/"modules").iterdir()) if (p/".git").exists()],
                 SUB / "haptic", SUB / "MoGe"]:
        digest.update(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo))
    work = work_root / name / digest.hexdigest()[:16]
    work.mkdir(parents=True, exist_ok=True)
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
    # TAPIR samples the first mask file by name, even when that mask is blank.
    # Its mask directory contains only observed frames, with original indices.
    velocity_masks = work / "tapir_masks"
    def velocity():
        from PIL import Image
        for i in range(len(frames)):
            path = masks / f"frame_{i:06d}_masks/object.png"
            with Image.open(path) as mask:
                has_object = mask.getbbox() is not None
            if has_object:
                link = velocity_masks / path.parent.name / path.name
                link.parent.mkdir(parents=True, exist_ok=True)
                if not link.exists():
                    link.symlink_to(path)
        return model("tapnet", RECON / "scripts", "tapir_velocity_tracking.py",
                                     "--video", video, "--mask-dir", velocity_masks, "--object", "object",
                                     "--checkpoint", RECON / "weights/tapnet/bootstapir_checkpoint_v2.pt")
    stage("velocity", velocity)
    track_dir = work / "obj_tracking_out/object"
    def track():
        model("sam3d", RECON / "modules/Fast-SAM3D", "track_object.py",
              "--config", "checkpoints/hf/pipeline.yaml", "--vid_dir", work, "--masks_root", masks,
              "--object_name", "object", "--init_frame", anchor, "--output_dir", track_dir,
              "--guidance_strength", 1, "--save_layout", "--fix_scale_to_init_frame",
              "--pose_guidance_strength", 0.5, "--num_pose_samples", 25, "--scoring_metric",
              "render_iou", "--pose_selection", "cluster", "--cluster_dist_thresh", 0.3,
              "--cluster_min_size", 3, "--cluster_w_rot", 1.5, "--chain_poses", "--post_optimize",
              "--no-enable_shape_icp", "--chain_on_diffusion", "--enable_ss_cache", "--euler_steps", 25,
              "--rotvel_json", work / "perframe_tracking_object/motion_stats.json")
        model("sam3d", RECON / "scripts", "convert_layout_to_camera_frame.py",
              "--input", track_dir / "combined_visualization/layout.json",
              "--output", work / "layout_camera_frame.json")
    stage("track", track)
    from refine import solve
    solve(ROOT, name, work, ref_masks / "object/object.obj", anchor, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "prompt", "run"], default="run", nargs="?")
    parser.add_argument("--video", choices=COUNTS)
    parser.add_argument("--frame", type=int, default=0, help="Reference frame for prompt collection")
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    args = parser.parse_args()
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
                reconstruct(name, frames, args.work.resolve(), config)
    if args.action == "check":
        print("MANO:", (ROOT / "mano_models/MANO_RIGHT.pkl").is_file())
        for p in [RECON / "modules/Fast-SAM3D/track_object.py", RECON / "modules/sam3/sam3",
                  RECON / "modules/sam-3d-objects/generate_mesh_sam3d.py", RECON / "modules/tapnet",
                  SUB / "haptic/demo.py", SUB / "MoGe/moge/model/v3.py"]:
            print("ready" if p.exists() else "missing", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
