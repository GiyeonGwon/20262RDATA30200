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

The object mesh is scaled once before bidirectional anchor-based tracking.
Candidate poses are evaluated by hand-occlusion-aware silhouette overlap
and depth consistency. Sustained disagreement triggers registration.
Short occlusions can use a stable recent hand-object relationship; holds
between close accepted observations are interpolated. Unobserved sequence
ends still receive poses. foundationpose.npz contains poses, initial scale
and per-frame source. Thresholds in config.json are shared across videos.
Refinement optimizes object scale/pose, hand translation, joint global
poses and selected finger flexion in sequence. Output is in meters in
the fixed OpenCV camera frame.
