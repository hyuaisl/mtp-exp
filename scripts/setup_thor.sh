#!/bin/bash
# Environment setup on Jetson Thor, run as the normal user:
#     bash scripts/setup_thor.sh
# Creates .venv/ (Python 3.12), installs requirements.txt and builds flash-attn 2.8.3 for sm_110 from source with
# scripts/flash_attn_2.8.3_sm110.patch, which adds sm_110 to its architecture list (MAX_JOBS sets the build parallelism).
# FLASH_ATTN_WHEEL=/path/to/flash_attn-2.8.3-*.whl installs an existing sm_110 wheel instead.
# The extensions in kernels/ are compiled on the first run.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
VENV=${VENV:-$REPO/.venv}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} PATH=${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
test -d "$VENV" || python3.12 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip wheel setuptools packaging
"$VENV/bin/python" -m pip install -r "$REPO/requirements.txt"
if [ -n "${FLASH_ATTN_WHEEL:-}" ]; then
  "$VENV/bin/python" -m pip install --no-deps "$FLASH_ATTN_WHEEL"
elif ! "$VENV/bin/python" -c "import flash_attn" 2> /dev/null; then
  SRC=${FLASH_ATTN_SRC:-$REPO/.build/flash-attention}
  test -d "$SRC" || git clone --depth 1 --branch v2.8.3 https://github.com/Dao-AILab/flash-attention.git "$SRC"
  (cd "$SRC" && (git apply --check "$REPO/scripts/flash_attn_2.8.3_sm110.patch" 2> /dev/null && git apply "$REPO/scripts/flash_attn_2.8.3_sm110.patch") || true)
  (cd "$SRC" && FLASH_ATTN_CUDA_ARCHS=110 FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=${MAX_JOBS:-4} "$VENV/bin/python" -m pip install --no-build-isolation .)
fi
"$VENV/bin/python" - <<'PY'
import torch, transformers, flash_attn
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0), "sm", torch.cuda.get_device_capability(0))
print("transformers", transformers.__version__, "flash_attn", flash_attn.__version__)
PY
echo "environment ready: $VENV"
