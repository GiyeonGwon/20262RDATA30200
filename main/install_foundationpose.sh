#!/usr/bin/env bash
# Run on the course Ubuntu GPU machine with CUDA 12.8.
set -eo pipefail
cd "$(dirname "$0")/../submodules/FoundationPose"
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda run -n foundationpose python --version >/dev/null 2>&1; then
    conda env create -f environment.yml
fi
conda activate foundationpose
export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
export MAX_JOBS=2
# CUDA 12.8 needs a supported GCC. Allow an explicit compiler override.
if [[ -z "${CC:-}" || -z "${CXX:-}" ]]; then
    for version in 14 13 12 11; do
        if command -v "gcc-$version" >/dev/null && command -v "g++-$version" >/dev/null; then
            export CC="${CC:-gcc-$version}" CXX="${CXX:-g++-$version}"
            break
        fi
    done
fi
if [[ -n "${CXX:-}" ]]; then
    export NVCC_CCBIN="${NVCC_CCBIN:-$CXX}"
fi
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install ninja setuptools wheel
python -m pip install --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git git+https://github.com/NVlabs/nvdiffrast.git
python -m pip install -r requirements.txt -r ../../main/aws-runtime-requirements.txt gdown
bash build_all_conda.sh
python -c 'import torch; import pytorch3d._C; import nvdiffrast.torch as dr; import smplx, rtree, fast_simplification; from estimater import FoundationPose; dr.RasterizeCudaContext(); print(torch.cuda.get_device_name(0))'
if [[ ! -s weights/2023-10-28-18-33-37/model_best.pth || ! -s weights/2024-01-11-20-02-45/model_best.pth ]]; then
    gdown --folder https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i -O weights
fi
for model in 2023-10-28-18-33-37 2024-01-11-20-02-45; do
    test -s "weights/$model/model_best.pth"
    test -s "weights/$model/config.yml"
done
