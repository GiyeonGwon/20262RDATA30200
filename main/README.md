# main/

HOI reconstruction pipeline for DATA302. One entry point (`main/run.py`) and one
configuration (`main/config.json`) for all videos. The only per-video inputs are the
manual SAM3 point prompts and the SAM3D anchor frame in `main/prompts/<video_id>.json`,
which the course rules allow. Random seeds are fixed (`seed` in `config.json`).

## Running this implementation

From the repository root, initialize FoundationPose with
`git submodule update --init --recursive -- submodules/FoundationPose`.
Keep the existing SAM 3, SAM 3D Objects, MoGe-3 and HaPTIC environments,
weights, course data and licensed MANO model. On the course Ubuntu GPU
instance run `bash main/install_foundationpose.sh`. Official scorer and
refiner downloads are stored under submodules/FoundationPose/weights.

Collect an anchor and object click with `python main/run.py prompt --video easy_01 --frame 40`.
Committed prompts are reused automatically. Run
`python main/run.py run --video easy_01` or omit --video for all videos.
For previously preprocessed data pass
`--reuse-preprocessing /absolute/path/work/easy_01/OLD_HASH`.
Specify the original cache for the same input and prompt on retries too.
The new cache links to its inputs; retain the old preprocessing files.
The old motion and tracking outputs are unused. Check the final result with
`python tools/overlay.py --video_id easy_01 --side-by-side --out results/easy_01_overlay.mp4`.

### AWS runs after setup

Run the pipeline from the existing FoundationPose environment. Install the
additional runtime dependencies once when updating an existing environment.

```bash
conda run -n foundationpose python -m pip install -r main/aws-runtime-requirements.txt
conda run --no-capture-output -n foundationpose python main/run.py check
conda run --no-capture-output -n foundationpose python -u main/run.py run --video easy_02
```

Before running the remaining videos on AWS, test one real frame with MoGe-3
and verify the HaPTIC checkpoint and config paths:

```bash
bash main/prepare_aws.sh normal_01
```

If the MoGe test fails with Triton's `KeyError: 'ier_type'`, run
`bash main/prepare_aws.sh --install normal_01`. This installs the CUDA 12.8
PyTorch 2.10.0 and torchvision 0.25.0 wheels in the MoGe environment. PyTorch's
wheel selects the corresponding Triton dependency. The script checks the
existing model environments and creates the HaPTIC release symlink only when
the checkpoint and config are both present in the nested AWS download.
The single-frame depth test uses a temporary directory.

The six object prompts are already committed. Use a different `--video` value
for each sequence, or omit it to process all six. On the current AWS machine,
keep the converted `mano_models/MANO_RIGHT.pkl` already used by the successful
run. Keep SAM3, SAM3D, MoGe and HaPTIC in their existing Conda environments.

To reuse a completed FoundationPose cache for a video with the same frames and
prompt, pass its directory with `--refine-cache`; only the refinement runs again:

```bash
conda run --no-capture-output -n foundationpose python -u main/run.py run \
  --video easy_01 --refine-cache work/easy_01/<HASH>
```

Both commands write to `results/`. To generate a video from a completed result:

```bash
conda run --no-capture-output -n foundationpose python tools/overlay.py \
  --video_id easy_02 --side-by-side
```

## Pipeline

1. **frames, masks**: frames are extracted and SAM3 propagates the committed point prompt
   (object and right hand masks).
2. **depth**: MoGe-3 gives metric depth and intrinsics. Per-frame depth is aligned to the
   anchor frame using static background pixels (`depth_calibration.py`).
3. **hand**: HaPTIC gives the MANO hand trajectory.
4. **mesh**: SAM 3D Objects reconstructs the object at the anchor frame. Texture seam
   vertices are welded before the largest connected part is kept (`geometry.py`).
5. **foundationpose**: the mesh is scaled once at the anchor, then FoundationPose tracks
   forward and backward from it. Candidates are scored by hand-occlusion-aware silhouette
   overlap and depth consistency. Re-registration only accepts hypotheses within a bounded
   rotation from the previous pose (symmetric shapes otherwise flip by about 180 degrees).
6. **refine** (`refine.py`): TAPIR point tracks, object scale and pose, joint hand
   rotation and object pose, then finger flexion. Afterwards one constant hand translation
   per video is solved on frames where the object moves (`contact_offset.py`), followed by
   small, temporally smooth per-frame shifts (at most 1.5 cm) that resolve hand-object
   penetration.

Output is in meters in the fixed OpenCV camera frame. All thresholds and weights in
`config.json` are shared across videos.
