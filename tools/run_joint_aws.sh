#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
key="$HOME/Downloads/ku-cv-04-key.pem"
server="ubuntu@${1:-3.145.18.27}"
revision=$(git rev-parse HEAD)
remote="data302-joint-$revision"
ssh -i "$key" "$server" "mkdir -p '$remote'"
git archive HEAD main | ssh -i "$key" "$server" "tar -xf - -C '$remote'"
ssh -i "$key" "$server" "bash -s -- '$remote'" <<'AWS'
set -euo pipefail
cd "$HOME/$1"
export PATH="$HOME/miniforge3/bin:$PATH"
repo="$HOME/projects/20262RDATA30200"
exec 9>run.lock
flock -n 9 || { echo "Already running"; exit 1; }
for item in data mano_models submodules; do
  test -d "$repo/$item"
  if [ ! -e "$item" ]; then ln -s "$repo/$item" "$item"; fi
done
mkdir -p results
files=()
for v in easy_01 easy_02 normal_01 normal_02 hard_01 hard_02; do
  files+=("$v.json" "$v.glb")
  if [[ -f "$v.done" && -s "results/$v.json" && -s "results/$v.glb" ]]; then
    echo "$v completed"
    continue
  fi
  cache=""
  for marker in "$repo/work/$v"/*/foundationpose.done; do
    [[ -f "$marker" ]] || continue
    if [[ -z "$cache" || "$marker" -nt "$cache/foundationpose.done" ]]; then
      cache="${marker%/*}"
    fi
  done
  echo "===== $v $cache ====="
  args=(run --video "$v")
  if [[ -n "$cache" ]]; then args+=(--reuse-preprocessing "$cache"); fi
  conda run --no-capture-output -n foundationpose python -u main/run.py "${args[@]}" 2>&1 | tee "$v.log"
  test -s "results/$v.json"
  test -s "results/$v.glb"
  touch "$v.done"
done
(
  cd results
  python3 -m zipfile -c ../results.zip "${files[@]}"
  python3 -m zipfile -t ../results.zip
)
shopt -s nullglob
diagnostics=(*.log work/*/*/anchor_overlay.jpg)
python3 -m zipfile -c diagnostics.zip "${diagnostics[@]}"
AWS
dest=$(mktemp -d "$HOME/Downloads/DATA302-joint-XXXXXX")
scp -i "$key" "$server:$remote/results.zip" "$dest/results.zip"
scp -i "$key" "$server:$remote/diagnostics.zip" "$dest/diagnostics.zip"
unzip -tq "$dest/results.zip"
echo "$dest/results.zip"
open -R "$dest/results.zip"
