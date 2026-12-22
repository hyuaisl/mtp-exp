#!/bin/bash
# Download the checkpoint from the Hugging Face Hub (log in first with `hf auth login`):
#     bash scripts/download.sh
#   -> checkpoints/Alpamayo-MTP-K8/model.pt   (9.95 GB, fp32)      from s0nh/Alpamayo-MTP-K8
# The test set is not downloaded: the scenes come from the NVIDIA PhysicalAI-Autonomous-Vehicles dataset, whose license does not
# allow redistribution. Build data/test72.parquet from the official dataset with scripts/build_test_set.py.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$REPO/.venv/bin/python}
"$PY" - "$REPO" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download
repo = Path(sys.argv[1])
for repo_id, kind, name, dest in (("s0nh/Alpamayo-MTP-K8", "model", "model.pt", repo / "checkpoints/Alpamayo-MTP-K8"),
                                  ("s0nh/Alpamayo-MTP-K8", "model", "model.pt.sha256", repo / "checkpoints/Alpamayo-MTP-K8")):
    print(hf_hub_download(repo_id, name, repo_type=kind, local_dir=dest), flush=True)
PY
(cd "$REPO/checkpoints/Alpamayo-MTP-K8" && sha256sum -c model.pt.sha256)
