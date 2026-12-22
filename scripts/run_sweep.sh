#!/bin/bash
# Locks the clocks, then decodes the 72 test scenes at every head count H = 1..8 and writes rows.jsonl.
#   bash scripts/run_sweep.sh [OUT]            OUT defaults to results/head_sweep
# Inputs: checkpoints/Alpamayo-MTP-K8/model.pt (scripts/download.sh) and data/test72.parquet (scripts/build_test_set.py);
# override with CKPT, TEST_SET.
# Other settings: HEADS (1,2,3,4,5,6,7,8), PY (.venv/bin/python), REPEATS (3), PRECONDITION_S (180), LIMIT (all scenes).
# Nothing else should run on the Thor meanwhile. $OUT/DONE or $OUT/FAILED marks the end.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$REPO/.venv/bin/python}
CKPT=${CKPT:-$REPO/checkpoints/Alpamayo-MTP-K8/model.pt}
TEST_SET=${TEST_SET:-$REPO/data/test72.parquet}
OUT=${1:-$REPO/results/head_sweep}
export TORCH_EXTENSIONS_DIR=$REPO/.torch_extensions CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} PATH=${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
unset PYTHONPATH
mkdir -p "$OUT"
cd "$REPO"
sudo -n /usr/local/sbin/thor-bench-prep > "$OUT/bench_prep.log" 2>&1 || { echo "thor-bench-prep failed (see $OUT/bench_prep.log)" > "$OUT/FAILED"; exit 1; }
if "$PY" -u run_sweep.py --weights "$CKPT" --test-set "$TEST_SET" --out "$OUT" --heads "${HEADS:-1,2,3,4,5,6,7,8}" \
     --repeats "${REPEATS:-3}" --precondition-s "${PRECONDITION_S:-180}" ${LIMIT:+--limit $LIMIT} > "$OUT/run.log" 2>&1; then
  touch "$OUT/DONE"
else
  echo "run_sweep.py exit $?" > "$OUT/FAILED"
fi
