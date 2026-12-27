#!/usr/bin/env bash
# Isolated copy of the ROCm wheel with NVIDIA's Dory2 PR, no system Python edits.
set -euo pipefail
python3 -m venv toolenv
toolenv/bin/pip install uv
toolenv/bin/uv venv -p /usr/bin/python3 venv314
toolenv/bin/uv pip install --python venv314/bin/python pip
venv314/bin/python -m pip install --extra-index-url https://wheels.vllm.ai/rocm/ rocm-sdk-core==10.1.0 --no-deps
toolenv/bin/uv pip install --python venv314/bin/python 'vllm==0.36.0+rocm101' --extra-index-url https://wheels.vllm.ai/rocm/
base=8c7331b47ba2d2bf40526670c4c6251f82fb3e20
pr=46aa641c55ba7f2462039409f367bfa9d524805c
git init v-pr
git -C v-pr fetch --depth 1 https://github.com/vllm-project/vllm.git "$base" "$pr"
git -C v-pr checkout --detach "$pr"
git -C v-pr diff "$base" "$pr" -- vllm > dory-vllm.patch
mkdir overlay
cp -a --reflink=auto venv314/lib/python3.14/site-packages/vllm overlay/
f=vllm/v1/worker/gpu/cudagraph_utils.py
git -C v-pr show "$base:$f" >base.py
git merge-file -p "overlay/$f" base.py "v-pr/$f" >merged.py
(cd overlay && git apply --exclude="$f" ../dory-vllm.patch)
cp merged.py "overlay/$f"
PYTHONPATH="$PWD/overlay" venv314/bin/python -c 'import vllm.model_executor.models.dory2'
