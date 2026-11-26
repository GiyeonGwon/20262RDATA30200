#!/usr/bin/env bash
# Repair and check the existing AWS environments before reconstruction.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"

if [[ ${1:-} == --install ]]; then
    install=true
    shift
else
    install=false
fi
if [[ $# != 1 ]]; then
    echo "Usage: bash main/prepare_aws.sh [--install] VIDEO_ID" >&2
    exit 2
fi
frame="$root/data/$1/frames/000000.jpg"
if [[ ! -s "$frame" ]]; then
    echo "Missing input frame: $frame" >&2
    exit 1
fi
if ! command -v conda >/dev/null && [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
fi
moge_env="${HOI_ENV_MOGE3:-moge3}"

haptic="$root/submodules/haptic"
checkpoint="${HAPTIC_CKPT:-output/release/mix_all/checkpoints/last.ckpt}"
[[ "$checkpoint" == /* ]] || checkpoint="$haptic/$checkpoint"
default_release="$haptic/output/release"
nested_release="$haptic/output/output/release"
if [[ -z "${HAPTIC_CKPT:-}" && ! -e "$default_release" && ! -L "$default_release" &&
      -s "$nested_release/mix_all/config.yaml" && -s "$nested_release/mix_all/checkpoints/last.ckpt" ]]; then
    ln -s output/release "$default_release"
fi
config="${checkpoint%%/checkpoints*}/config.yaml"
for path in "$checkpoint" "$config"; do
    if [[ ! -s "$path" ]]; then
        echo "Missing HaPTIC file: $path" >&2
        exit 1
    fi
done

if "$install"; then
    conda run --no-capture-output -n "$moge_env" python -m pip install \
        --index-url https://download.pytorch.org/whl/cu128 \
        'torch==2.10.0+cu128' 'torchvision==0.25.0+cu128'
fi

conda run -n "$moge_env" python -c '
from importlib.metadata import version
import torch
import torchvision
import triton
flex_version = version("flex-gemm")
print(f"MoGe environment: torch={torch.__version__}, torchvision={torchvision.__version__}, triton={triton.__version__}, flex-gemm={flex_version}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in the MoGe environment")
'

probe="$(mktemp -d)"
trap 'rm -rf -- "$probe"' EXIT
mkdir "$probe/frames" "$probe/output"
ln -s "$frame" "$probe/frames/000000.jpg"
(
    cd "$root/submodules/MoGe"
    conda run --no-capture-output -n "$moge_env" python "$root/main/initialize.py" \
        depth "$probe/frames" "$probe/output"
)
test -s "$probe/output/K.npy"
test -s "$probe/output/depth/000000.npy"
echo "AWS preflight passed for $1 (MoGe depth and HaPTIC file paths)"
