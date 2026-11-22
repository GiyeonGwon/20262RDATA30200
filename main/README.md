# main/

Your pipeline. Requirements:

* **One entry point** that runs every video in `data/` and writes `results/<video_id>.json` and
  `results/<video_id>.glb` [TBD: required name, e.g. `python main/run.py --config main/config.yaml`].
* **One configuration** for all videos: no per-video code paths or hand-tuned parameters.
* Reproducible: the TAs re-run it on a sample of submissions with only `data/`, `mano_models/` and
  public model weights. Fix random seeds where you can.

## Running this implementation

Use the project root as the working directory. The three top-level submodule
paths are part of the interface. Do As I Do supplies its modified SAM 3,
SAM 3D Objects, Fast-SAM3D and TAPNet repositories recursively.

```bash
GIT_LFS_SKIP_SMUDGE=1 git submodule add https://github.com/malik-group/do-as-i-do.git submodules/do-as-i-do
git submodule add https://github.com/JudyYe/haptic.git submodules/haptic
git submodule add https://github.com/microsoft/MoGe.git submodules/MoGe
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive
git submodule status --recursive
python3 main/run.py check
```

Record the submodule commits with your project. Keep weights outside Git.
Follow the installation and checkpoint instructions in the three upstream
repositories. For Do As I Do, use its reconstruction guide for the sam3,
sam3d (including both SAM 3D checkpoint directories and rasterizer) and tapnet
environments and its BootsTAPIR checkpoint. Its full hand/robot demo is not
invoked. For HaPTIC, run the official installer in its environment, make the
licensed MANO file available at both the course location and the upstream
assets/mano/MANO_RIGHT.pkl path. The default HaPTIC checkpoint is
output/release/mix_all/checkpoints/last.ckpt relative to its repository.
HAPTIC_CKPT can override this; retain the matching adjacent model config.
For MoGe, install the microsoft/MoGe package with its v3 dependencies in
the moge3 environment. It uses the Ruicheng/moge-3-vitl checkpoint.

The driver calls conda environments sam3, sam3d, tapnet, haptic and moge3.
Override their names with HOI_ENV_SAM3, HOI_ENV_SAM3D, HOI_ENV_TAPNET,
HOI_ENV_HAPTIC or HOI_ENV_MOGE3. The driver/refinement environment needs
Linux, working CUDA PyTorch, PyTorch3D, nvdiffrast, smplx, NumPy, SciPy,
OpenCV, Pillow, trimesh 4.x, rtree, scikit-image, fast-simplification and
ffmpeg on PATH. The MANO reader may also need chumpy and a compatible NumPy
version for the legacy pickle. Initialize with the public weights before
running. Include the weight sources and git revisions with the reproduction
instructions for submission.

1. Read the frames and manually choose one anchor per video. With matplotlib
   installed, record one or more positive object points in original pixels:
   `python3 main/run.py prompt --video easy_01 --frame 0`. Enter saves the
   points to main/prompts/easy_01.json. Repeat for the six videos and keep
   those small JSON files with main.zip. Choose any permitted anchor; frame
   zero is only an example. Click on visible object surface. The hand prompt
   is the same text for all videos. The click UI can run on the Mac.
2. On the GPU run `python main/run.py run --video easy_01`. With no
   `--video`, the same configuration processes all six sequences.
   `--work PATH` selects persistent storage for per-video intermediate
   results. The work directory may be large. Completed model stages are
   reused on a retry; use a new work directory after changing model weights
   or local model source without committing.
3. Check the output with the course tools/overlay.py and tools/mesh_view.py.
   Final JSON/GLB files go in results/. The object GLB is centered after
   decimation and its translations are adjusted for that same center.

## Reconstruction and refinement

SAM 3 masks are propagated from the anchor. MoGe-3 predicts metric depths;
the median intrinsics across frames provide one fixed camera. HaPTIC takes
right-hand mask boxes and those intrinsics, integrates clip-relative depth,
and transfers its predicted camera-space hand centroid to the shared-beta
MANO model. Do As I Do builds an anchor mesh and runs its TAPIR-guided
Fast-SAM3D tracker. Its own internal depth backbone remains part of its
pretrained tracker. Only the OpenCV-converted tracker output initializes
our object path. Missing object poses are interpolated by SLERP and linear
translation, with endpoint hold. Metric size is initialized from the anchor
mask/depth spread and the mesh projected extents.

config.json contains shared initial hyperparameters. Stages are object
(scale and pose), translation (hand translation), joint (both global poses)
and finger (selected local hinges). The object/hand silhouette losses ignore
pixels occluded by the observed other mask. Depth compares rendered surface Z
to valid MoGe-3 Z in the observed mask. Contact uses the five fingertip skin
vertices with 2D and 3D proximity that persists into a neighboring frame.
Penetration uses all 778 hand vertices against a trilinearly sampled canonical
signed distance field. At the finger stage each candidate finger tests each
of its three joints at ±5 degrees, accepts only a smaller gap, improved local
mask and no increased penetration within numerical tolerance, and optimizes
the selected scalar bend continuously. Root poses, shape, scale and all other
joints stay fixed there. Bend axes are estimated from the neutral MANO
phalanx directions and palm normal. All poses are reported in the course
fixed OpenCV camera frame, in meters.
