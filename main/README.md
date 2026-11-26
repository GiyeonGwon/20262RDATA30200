# main/

Your pipeline. Requirements:

* **One entry point** that runs every video in `data/` and writes `results/<video_id>.json` and
  `results/<video_id>.glb` [TBD: required name, e.g. `python main/run.py --config main/config.yaml`].
* **One configuration** for all videos: no per-video code paths or hand-tuned parameters.
* Reproducible: the TAs re-run it on a sample of submissions with only `data/`, `mano_models/` and
  public model weights. Fix random seeds where you can.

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
prompt, use `--refine-cache` with its exact directory. For the current AWS
`easy_01` cache:

```bash
conda run --no-capture-output -n foundationpose python -u main/run.py run \
  --video easy_01 --refine-cache work/easy_01/96c52adefe764ff8
```

Both commands write to `results/`. To generate a video from a completed result:

```bash
conda run --no-capture-output -n foundationpose python tools/overlay.py \
  --video_id easy_02 --side-by-side
```

The object mesh is scaled once before bidirectional anchor-based tracking.
Candidate poses are evaluated by hand-occlusion-aware silhouette overlap
and depth consistency. Sustained disagreement triggers registration.
Short occlusions can use a stable recent hand-object relationship; holds
between close accepted observations are interpolated. Unobserved sequence
ends still receive poses. foundationpose.npz contains poses, initial scale
and per-frame source. Thresholds in config.json are shared across videos.
Refinement optimizes object scale and pose, then joint hand rotation and
object pose, then selected finger flexion. Each frame uses its original
HaPTIC hand translation throughout refinement. Output is in meters in the
fixed OpenCV camera frame.
